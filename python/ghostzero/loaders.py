"""Zero-dependency real-sensor loaders for KITTI Velodyne .bin and Intel RealSense / TUM 16-bit PNG streams."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple, Union
import numpy as np
from PIL import Image


def load_kitti_velodyne_bin(path: Union[str, Path]) -> np.ndarray:
    """Load a standard KITTI Velodyne HDL-64E binary point cloud (.bin -> float32 [N, 4]: x, y, z, reflectance)."""
    raw = np.fromfile(str(path), dtype=np.float32)
    if raw.size % 4 != 0:
        raise ValueError(f"KITTI .bin float count {raw.size} is not divisible by 4")
    return raw.reshape(-1, 4)


def project_kitti_to_range_image(
    points_xyzi: np.ndarray,
    height: int = 64,
    width: int = 1024,
    fov_up_deg: float = 3.0,
    fov_down_deg: float = -25.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Project a 3D LiDAR point cloud [N, 4] (x fwd, y left, z up, intensity) onto a spherical range & intensity image.

    Keeps the closest valid return per pixel (exact occlusion order) for immediate GhostZeroDepthFilter ingestion.
    """
    pts = np.asarray(points_xyzi, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3:
        raise ValueError("Expected point cloud of shape [N, 3] or [N, 4]")
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    inten = pts[:, 3] if pts.shape[1] >= 4 else np.ones_like(x)

    rng = np.sqrt(x * x + y * y + z * z)
    valid = rng > 0.25
    x, y, z, rng, inten = x[valid], y[valid], z[valid], rng[valid], inten[valid]

    fov_up = np.deg2rad(fov_up_deg)
    fov_down = np.deg2rad(fov_down_deg)
    fov = abs(fov_down) + abs(fov_up)

    yaw = -np.arctan2(y, x)
    pitch = np.arcsin(np.clip(z / rng, -1.0, 1.0))

    proj_x = 0.5 * (yaw / np.pi + 1.0) * float(width)
    proj_y = (1.0 - (pitch + abs(fov_down)) / max(fov, 1e-6)) * float(height)

    ix = np.clip(np.floor(proj_x).astype(np.int32), 0, width - 1)
    iy = np.clip(np.floor(proj_y).astype(np.int32), 0, height - 1)

    depth_img = np.zeros((height, width), dtype=np.float32)
    int_img = np.zeros((height, width), dtype=np.float32)

    # Sort descending by range so nearest hit overwrites cleanly
    order = np.argsort(-rng)
    depth_img[iy[order], ix[order]] = rng[order].astype(np.float32)
    int_img[iy[order], ix[order]] = inten[order].astype(np.float32)
    return depth_img, int_img


def load_rgbd_16bit_png(
    depth_png_path: Union[str, Path],
    depth_scale_mm: float = 1000.0,
    ir_png_path: Optional[Union[str, Path]] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Load an Intel RealSense (depth_scale=1000) or TUM RGB-D (depth_scale=5000) 16-bit PNG depth frame."""
    d_raw = np.asarray(Image.open(depth_png_path), dtype=np.float32)
    depth_m = d_raw / float(depth_scale_mm)
    ir_arr: Optional[np.ndarray] = None
    if ir_png_path is not None:
        ir_raw = np.asarray(Image.open(ir_png_path), dtype=np.float32)
        if ir_raw.ndim == 3:
            ir_raw = ir_raw[..., 0]
        denom = 65535.0 if float(np.max(ir_raw)) > 255.0 else 255.0
        ir_arr = (ir_raw / denom).astype(np.float32)
    return depth_m, ir_arr
