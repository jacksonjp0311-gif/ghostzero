"""GhostZero: Zero-neural-weight, zero-PyTorch active solid-state LiDAR & RGB-D perception SDK."""

from .depth_engine import (
    GhostZeroDepthFilter,
    GhostZeroResult,
    detect_and_unfold_multipath_ghosts,
    em_wltr_inverse_depth,
    estimate_imu_ground_plane,
    straddle_flying_pixel_gate,
)
from .receipts import canonical_json_sha256, verify_receipt_file

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "GhostZeroDepthFilter",
    "GhostZeroResult",
    "estimate_imu_ground_plane",
    "detect_and_unfold_multipath_ghosts",
    "straddle_flying_pixel_gate",
    "em_wltr_inverse_depth",
    "canonical_json_sha256",
    "verify_receipt_file",
]
