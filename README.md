<p align="center">
  <img src="assets/banner.svg" alt="GhostZero v1.0.0 Zero-Neural-Weight Active Solid-State LiDAR and RGB-D Perception Engine" width="100%" />
</p>

<p align="center">
  <a href="https://jacksonjp0311-gif.github.io/ghostzero/"><img src="https://img.shields.io/badge/LIVE_WebGPU_Demo-Launch_in_Browser-00f5c4?style=for-the-badge&logo=webgl&logoColor=040812" alt="Launch Live WebGPU Demo" /></a>
  <a href="paper/ghostzero_paper.pdf"><img src="https://img.shields.io/badge/Research_Paper-PDF_(5_Pages)-38bdf8?style=for-the-badge&logo=adobeacrobatreader&logoColor=white" alt="Read PDF Paper" /></a>
  <a href="assets/showcase/ghostzero_gpu_bench_receipt.json"><img src="https://img.shields.io/badge/SHA--256_Verified-1080p_@_2.16ms-a78bfa?style=for-the-badge" alt="SHA-256 Verified Receipt" /></a>
  <img src="https://img.shields.io/badge/Neural_Weights-0.0_MB-fbbf24?style=for-the-badge" alt="0.0 MB Neural Weights" />
  <img src="https://img.shields.io/badge/License-MIT-94a3b8?style=for-the-badge" alt="MIT License" />
</p>

<h3 align="center">
  Real-time GPU active solid-state LiDAR &amp; RGB-D perception with <code>0.0 MB</code> neural weights.<br/>
  Collapses multi-path glass, wet-asphalt &amp; chrome ghosts <b>32x-40x</b> in <b>2.16 ms @ 1080p</b> under a strict <b>&lt;= 1.000</b> IEC laser pulse cap.
</h3>

---

## Try It Live in Your Browser (Zero Install WebGPU)

Click below to run the exact canonical **GhostZero WGSL compute shaders** live on your own GPU (Chrome 113+, Edge 113+, Safari 26+) with interactive split-screen Joint-Bilateral comparison, Shaded 3D Phosphor Contours, Active Beam Steering heatmap, and real-time camera orbit:

<p align="center">
  <a href="https://jacksonjp0311-gif.github.io/ghostzero/">
    <img src="assets/showcase/ghostzero_webgpu_live.webp" alt="GhostZero v1.0 Live WebGPU Simulator running at 78 FPS in Edge" width="96%" />
  </a>
  <br/>
  <em>Captured live in Microsoft Edge WebGPU (AMD RDNA 3, 960x540 @ 78 FPS, 0.9704 pulses/px, 0 console errors, 0 failed requests). <a href="https://jacksonjp0311-gif.github.io/ghostzero/"><b>Launch Interactive Ghost-Sensor Simulator -&gt;</b></a></em>
</p>

---

## Bare-Metal Hardware Proof (AMD Radeon 8060S, DX12, 10 ns Hardware Timestamps)

Every number below is sealed in a canonical SHA-256 hardware receipt ([`ghostzero_gpu_bench_receipt.json`](assets/showcase/ghostzero_gpu_bench_receipt.json) for 1080p and [`ghostzero_gpu_bench_720p_receipt.json`](assets/showcase/ghostzero_gpu_bench_720p_receipt.json) for 720p) and verified offline by **both** Rust (`ghostzero verify-receipt`) and Python (`ghostzero-py verify-receipt`). Ground truth (`gt_buf`) is **never bound** to Passes 2, 3, or 4 (hardware-enforced 100% blind inference).

<p align="center">
  <img src="assets/showcase/ghostzero_gpu_proof_card.svg" alt="GhostZero v1.0 Bare-Metal 1080p Proof Card" width="100%" />
</p>

### Full HD `1920x1080` (`2.07M` rays/frame, 12f Blind SE(3) | SHA `4836ba947af7612c`)

| Engine / Mode | Pulses/px | Full RMSE | Disocc Wake | Flying Px | Thin 9cm Pole | Glass/Puddle/Chrome | Blind F1 | Grazing Road | Filter GPU | End-to-End |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0_raw_1pulse_lidar` | `1.0000` | `173.80 cm` | `176.16 cm` | `2.46%` | `22.84 cm` | `459.70 cm` | `0.000` | `17.25 cm` | `0.36 ms` | `870.4 FPS` |
| `1_joint_bilateral_sdk` | `1.0000` | `173.52 cm` | `175.11 cm` | `1.62%` | `19.40 cm` | `459.51 cm` | `0.000` | `14.27 cm` | `0.37 ms` | `894.2 FPS` |
| `2_temporal_se3_ego_warp` | `1.0000` | `173.75 cm` | `176.19 cm` | `2.40%` | `21.81 cm` | `459.71 cm` | `0.000` | `16.28 cm` | `0.52 ms` | `776.2 FPS` |
| **`3_ghostzero_passive_1pulse`** | **`1.0000`** | **`31.71 cm`** *(5.5x)* | **`28.93 cm`** *(6.1x)* | `0.92%` | `8.55 cm` | **`13.10 cm`** *(35.1x)* | **`0.899`** | `6.56 cm` | `2.66 ms` | `247.5 FPS` |
| **`4_ghostzero_active_closed_loop`** | **`0.9812`** | **`42.95 cm`** *(4.0x)* | `77.30 cm` *(2.3x)* | **`0.69%`** *(-57.4%)* | **`5.46 cm`** *(-71.9%)* | **`14.26 cm`** *(32.2x)* | **`0.887`** | **`6.01 cm`** *(-57.9%)* | **`2.16 ms`** | **`271.6 FPS`** |

### HD `1280x720` (`0.92M` rays/frame, 12f Blind SE(3) | SHA `a493bb86a85b65b8`)

| Engine / Mode | Pulses/px | Full RMSE | Disocc Wake | Flying Px | Thin 9cm Pole | Glass/Puddle/Chrome | Blind F1 | Grazing Road | Filter GPU | End-to-End |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_joint_bilateral_sdk` | `1.0000` | `173.78 cm` | `174.48 cm` | `1.88%` | `24.34 cm` | `459.91 cm` | `0.000` | `14.25 cm` | `0.19 ms` | `2041.2 FPS` |
| **`3_ghostzero_passive_1pulse`** | **`1.0000`** | **`32.20 cm`** *(5.4x)* | **`29.80 cm`** *(5.9x)* | `0.96%` | `9.60 cm` | `12.27 cm` *(37.5x)* | **`0.900`** | `6.69 cm` | **`1.11 ms`** | **`607.0 FPS`** |
| **`4_ghostzero_active_closed_loop`** | **`0.9861`** | **`38.65 cm`** *(4.5x)* | **`47.44 cm`** *(3.7x)* | **`0.71%`** *(-62.2%)* | **`5.46 cm`** *(-77.6%)* | **`11.32 cm`** *(40.6x)* | **`0.892`** | **`5.90 cm`** *(-58.6%)* | **`1.15 ms`** | **`570.3 FPS`** |

> **Passive vs Active Mode:** Use **Passive (`mode=3`, 1.0000 pulse)** on fixed-scan spinning LiDAR or RGB-D cameras for minimum full-frame RMSE (`31.7 cm`) and disocclusion MAE (`28.9 cm`). Use **Active Closed-Loop (`mode=4`, 0.981 pulses)** on solid-state programmable LiDARs for the sharpest thin-pole safety (`5.46 cm`), lowest flying-pixel rate (`0.69%`), cleanest grazing roads (`5.90-6.01 cm`), and fastest 1080p filter latency (`2.16 ms`) strictly below the `1.000` IEC pulse cap.

---

## Visual Proof Gallery (Native `1920x1080` Bare-Metal Captures)

### 1. Full-Frame Comparison: Raw LiDAR vs Joint-Bilateral vs GhostZero Active vs Ground Truth
<p align="center">
  <img src="assets/showcase/ghostzero_showcase_compare.webp" alt="1920x1080 2x2 comparison of Raw LiDAR, Joint-Bilateral, GhostZero Active, and Ground Truth" width="100%" />
</p>

### 2. Unscaled 1:1 Native 1080p Loupe (Thin 9 cm Pole + Wet Asphalt Abyss + Framed Glass Door)
<p align="center">
  <img src="assets/showcase/ghostzero_loupe_1to1.webp" alt="1:1 native 1080p crop comparing Joint-Bilateral, GhostZero Active, and Ground Truth" width="100%" />
</p>

### 3. 1.5 m Lethal Depth Error Heatmap (Yellow = >= 1.5 m Navigation Hazard)
<p align="center">
  <img src="assets/showcase/ghostzero_error_heatmap.webp" alt="1.5m lethal error heatmap comparing Joint-Bilateral vs GhostZero Active" width="100%" />
</p>

### 4. Closed-Loop Active Solid-State Beam Map &amp; Shaded 3D Phosphor Contours
<p align="center">
  <img src="assets/showcase/ghostzero_beam_and_3d.webp" alt="Side-by-side Active Beam Steering Map and Shaded 3D Phosphor Surface" width="100%" />
</p>

---

## Architecture &amp; Mathematical Breakthroughs

<p align="center">
  <img src="assets/architecture.svg" alt="GhostZero Closed-Loop Single-Encoder GPU Architecture" width="100%" />
</p>

<p align="center">
  <img src="assets/ghostzero-math.svg" alt="GhostZero Four Blind Perception Laws and Four Honest Empirical Falsifications" width="100%" />
</p>

Read the complete mathematical derivations, ablation proofs, and deployment analysis in:
- **[Research Paper (Markdown)](paper/GHOSTZERO_PAPER.md)** | **[Typeset 5-Page Paper (PDF)](paper/ghostzero_paper.pdf)**
- **[Honest Claims &amp; Scientific Scope](docs/CLAIMS_AND_SCOPE.md)**
- **[Agent / Robotics Integration Skill](skills/ghostzero/SKILL.md)**

---

## 60-Second Drop-In Quickstart (5 Targets)

### 1. Native Rust `wgpu` GPU Benchmark &amp; Verifier (DX12 / Vulkan / Metal)
```bash
git clone https://github.com/jacksonjp0311-gif/ghostzero.git
cd ghostzero
cargo build --release

# Inspect GPU adapter & 10 ns hardware timestamp support
./target/release/ghostzero info

# Run bare-metal 1920x1080 benchmark & seal canonical SHA-256 receipt
./target/release/ghostzero bench --width 1920 --height 1080 --frames 12 --out-dir bench_1080p

# Verify sealed receipts offline (cross-language parity with Python)
./target/release/ghostzero verify-receipt assets/showcase/ghostzero_gpu_bench_receipt.json
./target/release/ghostzero verify-receipt assets/showcase/ghostzero_gpu_bench_720p_receipt.json

# Run Rust GPU & receipt unit tests
cargo test --release -- --nocapture
```

### 2. Zero-PyTorch Python / ROS 2 / Intel RealSense / OAK-D / KITTI SDK
```bash
pip install -e ".[dev]"
pytest -q tests/test_ghostzero_py.py
ghostzero-py verify-receipt assets/showcase/ghostzero_gpu_bench_receipt.json
```

```python
import numpy as np
from ghostzero import GhostZeroDepthFilter

# Drop straight into ROS 2 sensor_msgs/Image, RealSense, OAK-D, or Ouster/Livox streams
gz = GhostZeroDepthFilter(em_wltr_radius=2, metric_cutoff_m=0.50, pulse_cap=1.000)

res = gz.process_frame(
    depth_m=raw_depth_float32,       # [H, W] depth in meters
    intensity=lidar_or_ir_intensity, # Optional [H, W] raw return intensity
    pose_4x4=T_world_cam_4x4,        # Optional 4x4 SE(3) odometry pose
    K=intrinsics_3x3,                # Optional 3x3 pinhole intrinsics
)

clean_depth_m = res.depth_m          # Ghost-unfolded, pole-safe, zero-grazing-bias depth
ghost_mask = res.ghost_mask          # Boolean mask of detected multi-path specular ghosts
beam_map = res.beam_priority         # Next-frame active beam priority (strict mean <= 1.000)
```

### 3. Drop-In Cross-Engine Compute Shaders
| Target Engine / Stack | Drop-In Shader Path | Notes |
| :--- | :--- | :--- |
| **Native Rust `wgpu` / Browser WebGPU** | [`shaders/wgsl/`](shaders/wgsl/) | 7 canonical passes, strictly `<= 5` storage buffers/pass |
| **Vulkan / ROS 2 / Gazebo / Godot 4** | [`shaders/glsl/ghostzero_em_wltr.comp`](shaders/glsl/ghostzero_em_wltr.comp) | Standalone `q = 1/z` EM-WLTR GLSL 450 compute shader |
| **DX12 / Isaac Sim / Unreal 5 / Unity** | [`shaders/hlsl/ghostzero_perception.hlsl`](shaders/hlsl/ghostzero_perception.hlsl) | Standalone SM 6.0 HLSL straddle + EM-WLTR compute kernel |

---

## Repository Map

```text
ghostzero/
  src/                     Native Rust wgpu GPU engine, CLI, SHA-256 receipt sealer & SVG proof card
  shaders/wgsl/            7 canonical WebGPU/wgpu compute passes (shared 1:1 with docs/demo.js)
  shaders/glsl/            Drop-in Vulkan / ROS 2 / Gazebo / Godot 4 compute shader
  shaders/hlsl/            Drop-in DX12 / NVIDIA Isaac Sim / Unreal / Unity compute shader
  python/ghostzero/        Zero-PyTorch pure-NumPy ROS 2 / RealSense / KITTI SDK & receipt CLI
  tests/                   Pure-CPU Python unit tests (zero neural imports, exact grazing plane, pole, ghost, tamper)
  docs/                    Zero-install live WebGPU Ghost-Sensor simulator (GitHub Pages) & CLAIMS_AND_SCOPE.md
  paper/                   Full research paper (GHOSTZERO_PAPER.md + balanced 5-page ghostzero_paper.pdf)
  assets/                  Ghost-Sensor SVGs (banner, architecture, math) + lean 1080p showcase WebPs & SHA-256 receipts
  skills/ghostzero/        Drop-in agent integration skill
```

---

## License

Released under the [MIT License](LICENSE). Zero proprietary SDK lock-in, zero neural checkpoints, zero telemetry phoning home.
