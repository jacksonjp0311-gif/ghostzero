"""CPU unit tests for the GhostZero v2.0.0 zero-PyTorch Python / ROS 2 / RealSense / KITTI SDK."""

from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import ghostzero
from ghostzero import (
    GhostZeroDepthFilter,
    canonical_json_sha256,
    em_wltr_inverse_depth,
    load_kitti_velodyne_bin,
    load_rgbd_16bit_png,
    pierce_atmospheric_rain,
    project_kitti_to_range_image,
    straddle_flying_pixel_gate,
    unfold_frameless_glass_radar,
    verify_receipt_file,
)
from ghostzero.ros2_node import GhostZeroRos2Bridge


def test_zero_neural_imports() -> None:
    for forbidden in ("torch", "tensorflow", "onnxruntime", "keras", "jax", "transformers"):
        assert forbidden not in sys.modules, f"Forbidden module imported: {forbidden}"
    pkg_dir = Path(__file__).resolve().parents[1] / "python" / "ghostzero"
    for py_file in pkg_dir.glob("*.py"):
        src = py_file.read_text(encoding="utf-8")
        for tok in ("import torch", "import onnx", "import pickle", "from torch"):
            assert tok not in src, f"Forbidden token {tok} found in {py_file.name}"


def test_projective_inverse_depth_grazing_plane_exact() -> None:
    h, w = 96, 160
    fy = 110.0
    cy = 48.0
    v = np.arange(h, dtype=np.float64)[:, None]
    ry = (cy - v) / fy
    z_plane = np.where(ry < -0.06, -1.6 / np.minimum(ry, -0.06), 25.0)
    z_plane = np.broadcast_to(z_plane, (h, w)).astype(np.float32)

    out_clean = em_wltr_inverse_depth(z_plane, radius=2, metric_cutoff_m=0.50)
    road_band = (v[:, 0] >= 58) & (v[:, 0] <= 90)
    max_bias = float(np.max(np.abs(out_clean[road_band, 4:-4] - z_plane[road_band, 4:-4])))
    assert max_bias < 1e-4

    rng = np.random.default_rng(7)
    noisy = z_plane + rng.normal(0.0, 0.08, size=z_plane.shape).astype(np.float32)
    out_noisy = em_wltr_inverse_depth(noisy, radius=2, metric_cutoff_m=0.50)
    mae_raw = float(np.mean(np.abs(noisy[road_band, 4:-4] - z_plane[road_band, 4:-4])))
    mae_gz = float(np.mean(np.abs(out_noisy[road_band, 4:-4] - z_plane[road_band, 4:-4])))
    assert mae_gz < 0.55 * mae_raw


def test_straddle_gate_preserves_thin_pole_and_rejects_flying_pixel() -> None:
    h, w = 48, 64
    z = np.full((h, w), 12.0, dtype=np.float32)
    z[6:42, 20] = 4.0
    z[12:36, 40:52] = 4.0
    z[24, 39] = 7.8

    z_clean, fly_mask = straddle_flying_pixel_gate(z)
    assert float(np.max(np.abs(z_clean[10:38, 20] - 4.0))) < 0.02
    assert not bool(np.any(fly_mask[10:38, 20]))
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
    z_ground = np.where(ry < -0.02, -1.5 / np.minimum(ry, -0.02), 11.0)
    z_gt = np.minimum(z_ground, 11.0)
    z_gt = np.broadcast_to(z_gt, (h, w)).astype(np.float32).copy()

    z_gt[22:56, 50:90] = 4.5
    z_raw = z_gt.copy()
    rx = (u - cx) / fy
    r2 = (z_raw * z_raw) * (rx * rx + ry * ry + 1.0)
    intensity = (0.8 / np.maximum(r2, 0.1)).astype(np.float32)

    glass_inner = np.zeros((h, w), dtype=bool)
    glass_inner[27:51, 55:85] = True
    z_raw[glass_inner] = 11.0
    intensity[glass_inner] = 0.0005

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
    assert gz_mae < 0.35
    assert raw_mae / max(gz_mae, 1e-4) > 10.0
    assert res.telemetry["mean_pulse_budget"] <= 1.0001


def test_law6_rain_piercing_preserves_thin_pole() -> None:
    h, w = 64, 96
    z = np.full((h, w), 10.0, dtype=np.float32)
    inten = (0.7 / (z * z)).astype(np.float32)
    # 1px vertical steel pole (high reflectance, 1D vertical continuous)
    z[8:56, 30] = 2.5
    inten[8:56, 30] = 0.7 / (2.5 * 2.5)
    # 20 isolated close-range falling raindrops (ultra-low reflectance, 0D points)
    drops = [(15, 50), (22, 62), (35, 70), (45, 55), (28, 80)]
    for y, x in drops:
        z[y, x] = 1.6
        inten[y, x] = 0.02 / (1.6 * 1.6)

    z_clean, rain_mask = pierce_atmospheric_rain(z, intensity=inten)
    # Thin pole must be 100% preserved
    assert float(np.max(np.abs(z_clean[12:52, 30] - 2.5))) < 0.01
    # Every isolated raindrop must be detected and pierced back to 10.0m
    for y, x in drops:
        assert bool(rain_mask[y, x])
        assert abs(float(z_clean[y, x]) - 10.0) < 0.05


def test_law7_sparse_radar_frameless_glass_unfold() -> None:
    h, w = 80, 120
    u_n = np.arange(w, dtype=np.float64)[None, :] / w
    v_n = np.arange(h, dtype=np.float64)[:, None] / h
    # Tilted frameless infinite glass wall spanning right half (x >= 55) with NO visible frame!
    q_true = 0.22 + 0.08 * u_n + 0.01 * v_n
    z_glass_true = (1.0 / q_true).astype(np.float32)
    z_raw = np.full((h, w), 11.0, dtype=np.float32)
    inten = (0.7 / (z_raw * z_raw)).astype(np.float32)
    # Frameless glass region looks like 11.0m far wall with low specular reflectance
    z_raw[:, 55:] = 11.0
    inten[:, 55:] = 0.06 / (11.0 * 11.0)

    # Just 6 sparse 77 GHz radar points hitting the frameless glass wall + 4 hitting the left wall
    radar = np.array([
        [65, 20, float(z_glass_true[20, 65])],
        [95, 22, float(z_glass_true[22, 95])],
        [112, 45, float(z_glass_true[45, 112])],
        [72, 64, float(z_glass_true[64, 72])],
        [105, 68, float(z_glass_true[68, 105])],
        [85, 40, float(z_glass_true[40, 85])],
        [20, 30, 11.0],
        [35, 50, 11.0],
    ], dtype=np.float64)

    z_unf, gl_mask = unfold_frameless_glass_radar(z_raw, inten, radar)
    err = float(np.mean(np.abs(z_unf[:, 55:] - z_glass_true[:, 55:])))
    assert err < 0.05, f"Frameless glass error too high: {err:.3f}m"
    assert float(np.mean(gl_mask[:, 55:])) > 0.99
    assert float(np.mean(gl_mask[:, :50])) == 0.0


def test_kitti_and_realsense_loaders_and_ros2_bridge(tmp_path: Path) -> None:
    # 1. KITTI .bin round-trip -> spherical range image -> GhostZeroRos2Bridge
    pts = np.array([
        [5.0, 0.0, 0.0, 0.8],
        [5.0, 0.5, 0.2, 0.7],
        [10.0, -1.0, -0.5, 0.6],
    ], dtype=np.float32)
    bin_p = tmp_path / "000000.bin"
    pts.tofile(bin_p)
    loaded = load_kitti_velodyne_bin(bin_p)
    assert loaded.shape == (3, 4)
    d_img, i_img = project_kitti_to_range_image(loaded, height=32, width=128)
    assert d_img.shape == (32, 128)
    assert float(np.max(d_img)) > 9.0

    # 2. Intel RealSense 16-bit PNG loader
    d_mm = np.full((48, 64), 3500, dtype=np.uint16)
    png_p = tmp_path / "realsense_depth.png"
    Image.fromarray(d_mm).save(png_p)
    d_m, ir = load_rgbd_16bit_png(png_p, depth_scale_mm=1000.0)
    assert ir is None
    assert abs(float(np.mean(d_m)) - 3.5) < 1e-4

    # 3. ROS 2 bridge dry-run
    bridge = GhostZeroRos2Bridge()
    res = bridge.on_depth_frame(d_m)
    assert res.depth_m.shape == (48, 64)
    assert res.telemetry["neural_weights_mb"] == 0.0


def test_canonical_receipt_seal_and_tamper_rejection(tmp_path: Path) -> None:
    payload = {
        "schema_version": "ghostzero.gpu_bench.v2",
        "version": ghostzero.__version__,
        "width": 1920,
        "height": 1080,
        "neural_weights_mb": 0.0,
        "modes": [{"name": "4_ghostzero_active_closed_loop", "rmse_cm": 32.5}],
    }
    digest = canonical_json_sha256(payload)
    payload["sha256"] = digest
    rec_path = tmp_path / "receipt.json"
    rec_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    ok = verify_receipt_file(rec_path)
    assert ok["valid"] is True
    assert ok["computed_sha256"] == digest

    payload["modes"][0]["rmse_cm"] = 32.4
    rec_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    bad = verify_receipt_file(rec_path)
    assert bad["valid"] is False
