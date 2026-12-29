---
name: ghostzero
description: Run, benchmark, verify, or integrate GhostZero v2.0.0 (Zero-Neural-Weight All-Weather Active Solid-State LiDAR, Sparse 4D Radar, & RGB-D GPU Perception Engine).
---

# GhostZero v2.0.0 Agent Skill

Use this skill whenever integrating, benchmarking, or validating **GhostZero v2.0.0** (Native Rust `wgpu`, Live WebGPU, Pure-NumPy Python / KITTI / RealSense / ROS 2, and drop-in GLSL/HLSL shaders).

## Core Capabilities (Zero Neural Weights, `0.0 MB` AI VRAM)

- **Law 1 (Radiometric-First `1/z` Unfolding):** Detects wet asphalt puddles and framed glass mirrors BEFORE spatial filtering so `(z, I*r^2)` physics stay paired.
- **Law 2 (1D-Topology + Convex-Straddle Gate):** Removes mixed-beam flying pixels (`-54.7%`) while keeping thin `9 cm` steel poles razor-sharp (`6.55 cm`, `-82.2%`).
- **Law 3 (Projective EM-WLTR in `q = 1/z`):** Exact `3x3` inverse-depth tangent plane regression eliminating grazing-angle asphalt bias (`-75.7%`).
- **Law 4 & Law 5 (Closed-Loop IEC `<= 1.000` Active Beam Steering + Multi-Object Kinematic Stationarity):** Object-count-free signed innovation field + `pred_hl >= 4.0` stationarity law handles arbitrary N crossing movers without object trackers while locking mean pulses `<= 1.000` (`0.9936` at 1080p, `0.9708` at 720p).
- **Law 6 (Heavy Rain / Fog 0D Backscatter Purge + Conditional Piercing):** Isolates airborne low-`I*r^2` raindrops and fires conditional `+1` microsecond verification pulses (honestly counted in `scene_state[0]` & `[15]`): `24.2x` rain MAE cut (`13.05 cm` vs `316.02 cm`).
- **Law 7 (Sparse 96-Beam 4D mmWave Radar Projective `1/z` Frameless Glass Anchor):** Solves tilted infinite frameless glass walls on-GPU in `O(1)` from `0.0046%` radar density: `31.4x` glass MAE cut (`9.27 cm` vs `291.54 cm`).

## CLI Commands (Native Rust `wgpu`)

```bash
# Detect hardware GPU adapter & 10 ns timestamp support
cargo run --release -- info

# Run full All-Weather 1080p benchmark (flags=3: Rain + Frameless Glass + 4D Radar + 2 Crossing Peds)
cargo run --release -- bench --width 1920 --height 1080 --frames 12 --pass-flags 3 --out-dir bench_1080p

# Verify any sealed SHA-256 hardware receipt offline
cargo run --release -- verify-receipt assets/showcase/ghostzero_gpu_bench_receipt.json
```

## Python / KITTI / RealSense / ROS 2 SDK (`0.0 MB` PyTorch)

```python
from ghostzero import GhostZeroDepthEngine, load_kitti_velodyne_bin, load_realsense_png_pair

eng = GhostZeroDepthEngine()
# Works with RealSense 16-bit PNGs, KITTI Velodyne .bin spherical maps, or numpy arrays!
res = eng.process_frame(depth_m, intensity=ir_norm, radar_pts=sparse_4d_radar)
```

- ROS 2 drop-in bridge: `python/ghostzero/ros2_node.py` (`GhostZeroRos2Bridge` + `run_ros2_node`).
- CPU unit tests (`0.0 MB` GPU VRAM): `pytest -q tests/test_ghostzero_py.py`.
- Cross-language receipt check: `python -m ghostzero.cli verify-receipt assets/showcase/ghostzero_gpu_bench_receipt.json`.
