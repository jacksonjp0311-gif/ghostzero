---
name: ghostzero
description: Build, benchmark, verify SHA-256 receipts, or integrate GhostZero (zero-neural-weight GPU active solid-state LiDAR & RGB-D perception engine) into Rust wgpu, WebGPU, ROS 2, RealSense, Gazebo, or Isaac Sim pipelines.
---

# GhostZero Integration & Verification Skill

Use this skill whenever working with the **GhostZero** perception engine (`Rust wgpu`, `WebGPU`, `Python/ROS 2`, `GLSL`, `HLSL`).

## Core Invariants
1. **Zero Neural Weights (`0.0 MB`):** Never introduce PyTorch, ONNX, TensorRT, or learned weights into GhostZero core passes.
2. **Hardware-Enforced Blind Inference:** Never bind `gt_buf` (ground truth) to Pass 2, Pass 3, or Pass 4 shaders.
3. **Radiometric-First Ordering:** Always run Law 1 (`pass2_ghost_unfold` / `detect_and_unfold_multipath_ghosts`) on raw `(z, intensity)` BEFORE any spatial median, straddle, or tangent regression pass.
4. **Strict IEC Pulse Cap (`<= 1.000`):** Active beam steering (`mode = 4`) must stay at or below `1.000` mean pulses/pixel via workgroup-reduced hardware atomic accounting and Nyquist 2-frame refresh (`out_hl = 1.0` on calm-skipped pixels).
5. **Windows `wgpu 24` DX12 Backend:** Keep `wgpu::Backends::DX12` default on Windows (`src/gpu_engine.rs`) for `10 ns` hardware timestamp queries without Vulkan init instability.

## Common Commands
- **Check GPU & Hardware Timestamps:** `cargo run --release -- info`
- **Run Bare-Metal 1080p Benchmark:** `cargo run --release -- bench --width 1920 --height 1080 --frames 12 --out-dir bench_1080p`
- **Verify Receipt (Rust):** `cargo run --release -- verify-receipt assets/showcase/ghostzero_gpu_bench_receipt.json --brief`
- **Verify Receipt (Python):** `PYTHONPATH=python python -m ghostzero.cli verify-receipt assets/showcase/ghostzero_gpu_bench_receipt.json`
- **Run Rust & Python Tests:** `cargo test --release -- --nocapture` and `pytest -q tests/test_ghostzero_py.py`
- **Drop-In Python / ROS 2 / RealSense Filter:**
  ```python
  from ghostzero import GhostZeroDepthFilter
  gz = GhostZeroDepthFilter()
  res = gz.process_frame(depth_m, intensity=ir_intensity, pose_4x4=T_world_cam, K=K_3x3)
  clean_depth = res.depth_m
  next_frame_beams = res.beam_priority
  ```
