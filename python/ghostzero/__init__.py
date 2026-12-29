"""GhostZero v2.0.0: Zero-neural-weight all-weather LiDAR, 4D radar & RGB-D perception SDK."""

from .depth_engine import (
    GhostZeroDepthFilter,
    GhostZeroResult,
    detect_and_unfold_multipath_ghosts,
    em_wltr_inverse_depth,
    estimate_imu_ground_plane,
    pierce_atmospheric_rain,
    straddle_flying_pixel_gate,
    unfold_frameless_glass_radar,
)
from .loaders import (
    load_kitti_velodyne_bin,
    load_rgbd_16bit_png,
    project_kitti_to_range_image,
)
from .receipts import canonical_json_sha256, verify_receipt_file

__version__ = "2.0.0"

__all__ = [
    "__version__",
    "GhostZeroDepthFilter",
    "GhostZeroResult",
    "estimate_imu_ground_plane",
    "detect_and_unfold_multipath_ghosts",
    "unfold_frameless_glass_radar",
    "pierce_atmospheric_rain",
    "straddle_flying_pixel_gate",
    "em_wltr_inverse_depth",
    "load_kitti_velodyne_bin",
    "project_kitti_to_range_image",
    "load_rgbd_16bit_png",
    "canonical_json_sha256",
    "verify_receipt_file",
]
