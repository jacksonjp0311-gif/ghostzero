"""Drop-in ROS 2 rclpy perception node for GhostZero v2.0.0 (graceful dry-run when rclpy is absent)."""

from __future__ import annotations

from typing import Optional
import numpy as np
from .depth_engine import GhostZeroDepthFilter, GhostZeroResult


class GhostZeroRos2Bridge:
    """Framework-agnostic frame processor backing both live ROS 2 nodes and offline rosbag replay."""

    def __init__(self, em_wltr_radius: int = 2, metric_cutoff_m: float = 0.50, pulse_cap: float = 1.000) -> None:
        self.engine = GhostZeroDepthFilter(
            em_wltr_radius=em_wltr_radius,
            metric_cutoff_m=metric_cutoff_m,
            pulse_cap=pulse_cap,
        )

    def on_depth_frame(
        self,
        depth_m: np.ndarray,
        intensity: Optional[np.ndarray] = None,
        pose_4x4: Optional[np.ndarray] = None,
        K: Optional[np.ndarray] = None,
        radar_uvz: Optional[np.ndarray] = None,
    ) -> GhostZeroResult:
        return self.engine.process_frame(
            depth_m=depth_m,
            intensity=intensity,
            pose_4x4=pose_4x4,
            K=K,
            radar_uvz=radar_uvz,
        )


def run_ros2_node() -> None:  # pragma: no cover - requires live ROS 2 rclpy runtime
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import Image as RosImage

    class _GhostZeroNode(Node):
        def __init__(self) -> None:
            super().__init__("ghostzero_perception_node")
            self.bridge = GhostZeroRos2Bridge()
            self.sub_depth = self.create_subscription(RosImage, "/depth/image_raw", self._cb, 10)
            self.pub_clean = self.create_publisher(RosImage, "/ghostzero/depth_clean", 10)
            self.pub_beam = self.create_publisher(RosImage, "/ghostzero/beam_priority", 10)
            self.get_logger().info("GhostZero v2.0.0 ROS 2 node ready (0.0 MB neural weights)")

        def _cb(self, msg: RosImage) -> None:
            if msg.encoding == "32FC1":
                depth = np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.width)
            elif msg.encoding == "16UC1":
                depth = np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.width).astype(np.float32) * 0.001
            else:
                return
            res = self.bridge.on_depth_frame(depth)
            out_msg = RosImage()
            out_msg.header = msg.header
            out_msg.height = msg.height
            out_msg.width = msg.width
            out_msg.encoding = "32FC1"
            out_msg.step = msg.width * 4
            out_msg.data = res.depth_m.astype(np.float32).tobytes()
            self.pub_clean.publish(out_msg)

            beam_msg = RosImage()
            beam_msg.header = msg.header
            beam_msg.height = msg.height
            beam_msg.width = msg.width
            beam_msg.encoding = "32FC1"
            beam_msg.step = msg.width * 4
            beam_msg.data = res.beam_priority.astype(np.float32).tobytes()
            self.pub_beam.publish(beam_msg)

    rclpy.init()
    node = _GhostZeroNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
