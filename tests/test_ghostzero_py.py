"""CPU unit tests for the GhostZero zero-PyTorch Python / ROS 2 / RealSense SDK."""

from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import ghostzero
from ghostzero import (
    GhostZeroDepthFilter,
    canonical_json_sha256,
    em_wltr_inverse_depth,
    straddle_flying_pixel_gate,
    verify_receipt_file,
)


def test_zero_neural_imports() -> None:
    for forbidden in ("torch", "tensorflow", "onnxruntime", "keras", "jax", "transformers"):
        assert forbidden not in sys.modules, f"Forbidden module imported: {forbidden}"
    pkg_dir = Path(__file__).resolve().parents[1] / "python" / "ghostzero"
    for py_file in pkg_dir.glob("*.py"):
        src = py_file.read_text(encoding="utf-8")
        for tok in ("import torch", "import onnx", "import pickle", "from torch"):
            assert tok not in src, f"Forbidden token {tok} found in {py_file.name}"


def test_projective_inverse_depth_grazing_plane_exact() -> None:
    """An 84-degree grazing road plane is strictly linear in q = 1/z -> zero bias under EM-WLTR."""
    h, w = 96, 160
    fy = 110.0
    cy = 48.0
    v = np.arange(h, dtype=np.float64)[:, None]
    # Road at y = -1.6 m below camera (v > cy + 6 looks downward at grazing angle)
    ry = (cy - v) / fy
    z_plane = np.where(ry < -0.06, -1.6 / np.minimum(ry, -0.06), 25.0)
    z_plane = np.broadcast_to(z_plane, (h, w)).astype(np.float32)

    out_clean = em_wltr_inverse_depth(z_plane, radius=2, metric_cutoff_m=0.50)
    # Interior grazing band (z from ~4m to ~24m) must recover exact 0-bias plane
    road_band = (v[:, 0] >= 58) & (v[:, 0] <= 90)
    max_bias = float(np.max(np.abs(out_clean[road_band, 4:-4] - z_plane[road_band, 4:-4])))
    assert max_bias < 1e-4, f"Projective 1/z bias too high: {max_bias}"

    # Noisy grazing road should improve significantly
    rng = np.random.default_rng(7)
    noisy = z_plane + rng.normal(0.0, 0.08, size=z_plane.shape).astype(np.float32)
    out_noisy = em_wltr_inverse_depth(noisy, radius=2, metric_cutoff_m=0.50)
    mae_raw = float(np.mean(np.abs(noisy[road_band, 4:-4] - z_plane[road_band, 4:-4])))
    mae_gz = float(np.mean(np.abs(out_noisy[road_band, 4:-4] - z_plane[road_band, 4:-4])))
    assert mae_gz < 0.55 * mae_raw, f"EM-WLTR did not denoise grazing road: {mae_gz} vs {mae_raw}"


def test_straddle_gate_preserves_thin_pole_and_rejects_flying_pixel() -> None:
    h, w = 48, 64
    z = np.full((h, w), 12.0, dtype=np.float32)
    # 1-pixel vertical safety pole at x=20 (4.0m foreground)
    z[6:42, 20] = 4.0
    # Foreground box on right side (x=40..50 at 4.0m) with a mixed flying pixel at x=39 (7.8m)
    z[12:36, 40:52] = 4.0
    z[24, 39] = 7.8

    z_clean, fly_mask = straddle_flying_pixel_gate(z)
    # Thin vertical pole must be 100% preserved
    assert float(np.max(np.abs(z_clean[10:38, 20] - 4.0))) < 0.02
    assert not bool(np.any(fly_mask[10:38, 20]))
    # Straddling mixed flying pixel must be detected and snapped to foreground or background
    assert bool(fly_mask[24, 39])
    assert (abs(float(z_clean[24, 39]) - 4.0) < 0.05) or (abs(float(z_clean[24, 39]) - 12.0) < 0.05)


def test_radiometric_first_wet_floor_and_glass_ghost_unfold() -> None:
    h, w = 120, 160
    fy = 115.0
    cx, cy = 80.0, 60.0
    K = np.array([[fy, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    u = np.arange(w, dtype=np.float64)[None, :]
    v = np.arange(h, dtype=np.float64)[:, None]
    ry = (cy - v) / fy
    # Ground at y = -1.5 m, back wall at z = 11.0 m
    z_ground = np.where(ry < -0.02, -1.5 / np.minimum(ry, -0.02), 11.0)
    z_gt = np.minimum(z_ground, 11.0)
    z_gt = np.broadcast_to(z_gt, (h, w)).astype(np.float32).copy()

    # Framed glass door at z = 4.5 m covering x=50..90, y=22..56
    z_gt[22:56, 50:90] = 4.5
    z_raw = z_gt.copy()
    # Diffuse intensity follows 1/r^2
    rx = (u - cx) / fy
    r2 = (z_raw * z_raw) * (rx * rx + ry * ry + 1.0)
    intensity = (0.8 / np.maximum(r2, 0.1)).astype(np.float32)

    # Multi-path glass interior echoes back to 11.0m with low specular return
    glass_inner = np.zeros((h, w), dtype=bool)
    glass_inner[27:51, 55:85] = True
    z_raw[glass_inner] = 11.0
    intensity[glass_inner] = 0.0005

    # Wet asphalt puddle on floor (y=80..108, x=60..120) reflects 10.5m subsurface phantom
    puddle = np.zeros((h, w), dtype=bool)
    puddle[80:108, 60:120] = True
    z_raw[puddle] = 10.5
    intensity[puddle] = 0.0004

    filt = GhostZeroDepthFilter()
    res = filt.process_frame(z_raw, intensity=intensity, K=K)

    ghost_region = glass_inner | puddle
    raw_mae = float(np.mean(np.abs(z_raw[ghost_region] - z_gt[ghost_region])))
    gz_mae = float(np.mean(np.abs(res.depth_m[ghost_region] - z_gt[ghost_region])))

    assert raw_mae > 4.0
    assert gz_mae < 0.35, f"Ghost MAE too large: {gz_mae:.3f}m"
    assert raw_mae / max(gz_mae, 1e-4) > 10.0
    assert res.telemetry["mean_pulse_budget"] <= 1.0001
    assert res.telemetry["neural_weights_mb"] == 0.0


def test_canonical_receipt_seal_and_tamper_rejection(tmp_path: Path) -> None:
    payload = {
        "schema_version": "ghostzero.bench.v1",
        "version": ghostzero.__version__,
        "width": 1920,
        "height": 1080,
        "neural_weights_mb": 0.0,
        "modes": [{"name": "4_ghostzero_active_closed_loop", "rmse_cm": 42.5}],
    }
    digest = canonical_json_sha256(payload)
    payload["sha256"] = digest
    rec_path = tmp_path / "receipt.json"
    rec_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    ok = verify_receipt_file(rec_path)
    assert ok["valid"] is True
    assert ok["computed_sha256"] == digest

    # Tamper a single number and confirm deterministic rejection
    payload["modes"][0]["rmse_cm"] = 42.4
    rec_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    bad = verify_receipt_file(rec_path)
    assert bad["valid"] is False
