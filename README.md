<p align="center">
  <img src="assets/banner.svg" alt="GhostZero v2.0 All-Weather Active LiDAR + Sparse 4D Radar Perception Engine Banner" width="100%" />
</p>

<p align="center">
  <a href="https://jacksonjp0311-gif.github.io/ghostzero/"><img src="https://img.shields.io/badge/Live_WebGPU_v2.0-Launch_Simulator-00f5c4?style=for-the-badge&logo=webgl&logoColor=020612" alt="Live WebGPU Simulator" /></a>
  <a href="paper/ghostzero_paper.pdf"><img src="https://img.shields.io/badge/Technical_Paper-PDF_(v2.0)-38bdf8?style=for-the-badge&logo=adobeacrobatreader&logoColor=white" alt="Technical Paper PDF" /></a>
  <a href="assets/showcase/ghostzero_gpu_bench_receipt.json"><img src="https://img.shields.io/badge/SHA--256_Receipt-1080p_Verified-a78bfa?style=for-the-badge" alt="SHA-256 Receipt" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-fbbf24?style=for-the-badge" alt="MIT License" /></a>
</p>

<p align="center">
  <b>0.0 MB Neural Weights</b> | <b>2.57 ms @ 1080p (256 FPS)</b> | <b>31.4x Frameless Glass Cut</b> | <b>24.2x Heavy Rain Cut</b> | <b>Strict &lt;= 1.000 Pulse Cap</b>
</p>

---

## Why GhostZero v2.0?

Autonomous robots, mobile platforms, and solid-state LiDAR / RGB-D stacks still break on four real-world physics hazards that standard depth filters and neural upsamplers either blur out or misclassify:

1. **Frameless Infinite Tilted Glass Walls & Wet Asphalt Mirrors:** A single optical beam reflects off glass or standing water into a phantom `4-6 m` void (`291.5 cm` error). When a glass wall has no opaque frame in view, pure optical frame interpolation has nothing to anchor to.
2. **Heavy Rain & Airborne Fog Backscatter:** Falling droplets trigger near-field false obstacles (`316.0 cm` error). Naive "keep farthest return" filters erase thin `9 cm` steel poles and cables (`638 cm` error).
3. **Multiple Opposite-Moving Pedestrians & Disocclusion Wakes:** Single-object centroid tracking collapses the moment two people cross in opposite directions, leaving thick temporal wake trails.
4. **Strict Eye-Safety Laser Budgets (IEC 60825):** Firing extra laser pulses blindly violates hardware pulse budgets unless calm background pixels are skipped safely without corrupting moving obstacles.

**GhostZero v2.0** solves all four with **zero neural weights (`0.0 MB` AI VRAM)** and **100% blind zero-oracle inference** (`gt_buf` is physically unbound from Passes 2-4) inside a single cross-vendor GPU compute encoder (`DX12`, `Vulkan`, `Metal`, and live browser `WebGPU`), running in **`2.57 ms` (`256.5 FPS` total) at `1920x1080`** and **`1.48 ms` (`479.0 FPS` total) at `1280x720`** on an integrated AMD Radeon 8060S.

<p align="center">
  <img src="assets/showcase/ghostzero_showcase_compare.webp" alt="GhostZero v2.0 2x2 All-Weather 1080p Comparison" width="100%" />
</p>

> **Live Zero-Install Browser WebGPU Simulator:** [**Launch GhostZero v2.0 in your browser**](https://jacksonjp0311-gif.github.io/ghostzero/) (Chrome 113+ / Edge 113+ / Safari 26+) to toggle **Heavy Rain / Fog**, **Frameless Glass + 96-Beam 4D Radar**, orbit the rover camera, inspect the **Active Beam Steering Map**, and drag the split wiper live on your own GPU.

<p align="center">
  <img src="assets/showcase/ghostzero_webgpu_live.webp" alt="Live Browser WebGPU GhostZero v2.0 Simulator Screenshot" width="100%" />
</p>

---

## Verified Bare-Metal GPU Benchmarks (SHA-256 Sealed)

All measurements below were captured on an **AMD Radeon(TM) 8060S Graphics (DX12)** using `10 ns` hardware GPU `TimestampQuery` counters, hardware `atomicAdd` laser pulse accounting (`scene_state[0]` & `[15]`), and full `12`-frame blind SE(3) sequences containing **Heavy Rain (`flags=3`), a Frameless Tilted Glass Wall (`96` sparse 4D radar beams = `0.0046%` of 1080p), a Wet Asphalt Puddle, a Chrome Bollard, a Thin `9 cm` Pole, and Two Opposite-Moving Crossing Pedestrians**.

### 1920x1080 Full HD (`flags=3`, Receipt [`d0340576e53c249d`](assets/showcase/ghostzero_gpu_bench_receipt.json))

| Method | Mean Pulses | RMSE (cm) | Frameless Glass (cm) | Heavy Rain (cm) | Ghost All (cm) | Disocc (cm) | 9cm Pole (cm) | Road (cm) | Filter GPU (ms) | Total FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0_raw_1pulse_lidar` | `1.0000` | `205.60` | `291.67` | `316.06` | `367.91` | `166.96` | `39.81` | `21.43` | `0.56` | `679` |
| `1_joint_bilateral_sdk` | `1.0000` | `205.38` | `291.54` | `316.02` | `367.75` | `165.97` | `36.74` | `18.55` | `0.56` | `686` |
| `2_temporal_se3_ego_warp` | `1.0000` | `205.56` | `291.64` | `316.06` | `367.89` | `167.00` | `39.20` | `20.43` | `0.65` | `588` |
| `3_ghostzero_passive_1pulse` | `1.0000` | `34.51` | `8.81` | `20.05` | `17.97` | `34.91` | `12.75` | `5.90` | `5.93` | `117` |
| **`4_ghostzero_active_closed_loop`** | **`0.9936`** | **`33.37` (6.2x)** | **`9.27` (31.4x)** | **`13.05` (24.2x)** | **`18.20` (20.2x)** | **`34.47` (4.8x)** | **`6.55` (-82.2%)** | **`4.50` (-75.7%)** | **`2.57 ms`** | **`256.5 FPS`** |

### 1280x720 HD (`flags=3`, Receipt [`730f5579fca90a3c`](assets/showcase/ghostzero_gpu_bench_720p_receipt.json))

| Method | Mean Pulses | RMSE (cm) | Frameless Glass (cm) | Heavy Rain (cm) | Ghost All (cm) | Disocc (cm) | 9cm Pole (cm) | Road (cm) | Filter GPU (ms) | Total FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_joint_bilateral_sdk` | `1.0000` | `205.56` | `292.02` | `316.40` | `368.05` | `166.42` | `42.63` | `18.53` | `0.29` | `1580` |
| `3_ghostzero_passive_1pulse` | `1.0000` | `34.87` | `11.05` | `20.64` | `18.88` | `33.80` | `15.42` | `6.03` | `1.46` | `492` |
| **`4_ghostzero_active_closed_loop`** | **`0.9708`** | **`33.77` (6.1x)** | **`13.32` (21.9x)** | **`13.69` (23.1x)** | **`19.84` (18.6x)** | **`32.85` (5.1x)** | **`7.61` (-82.1%)** | **`4.77` (-74.3%)** | **`1.48 ms`** | **`479.0 FPS`** |

> Notice that under a **strictly lower** mean pulse budget (`0.9936 <= 1.000` at 1080p, `0.9708 <= 1.000` at 720p), **GhostZero Active Closed-Loop outperforms even GhostZero Passive** on overall RMSE, Heavy Rain MAE (`13.05 cm` vs `20.05 cm`), Thin Pole MAE (`6.55 cm` vs `12.75 cm`, `2x` sharper!), Disocclusion MAE, and Grazing Road MAE simultaneously.

<p align="center">
  <img src="assets/showcase/ghostzero_gpu_proof_card.svg" alt="GhostZero v2.0 Hardware Proof Card SVG" width="100%" />
</p>

---

## Visual Forensics: 1:1 Native 1080p Loupe, 1.5m Lethal Error Map & Active Beam Steering

<p align="center">
  <img src="assets/showcase/ghostzero_loupe_1to1.webp" alt="1:1 Native 1080p Crop Comparison" width="100%" />
</p>

<p align="center">
  <img src="assets/showcase/ghostzero_error_heatmap.webp" alt="1.5m Lethal Error Heatmap Comparison" width="100%" />
</p>

<p align="center">
  <img src="assets/showcase/ghostzero_beam_and_3d.webp" alt="Active Solid-State Beam Steering and Shaded 3D Phosphor Surface" width="100%" />
</p>

---

## Seven Blind All-Weather Laws & Seven Honest Falsifications

Every equation in GhostZero v2.0 was discovered and stress-tested inside blind zero-oracle Python wave/sensor labs before a single WGSL compute shader was written. Every idea that failed empirical testing (`X1` through `X7`) is explicitly documented alongside the physical law that replaced it.

<p align="center">
  <img src="assets/ghostzero-math.svg" alt="GhostZero v2.0 Seven Laws and Seven Honest Falsifications" width="100%" />
</p>

### Key v2.0 Mathematical Breakthroughs

- **Law 5 (Multi-Object Signed Innovation Field & Kinematic Stationarity Theorem):** A moving body of physical width $W$ and velocity $v$ dwells over any static pixel for at most $T_{\text{dwell}} = W / v$ frames (`0.52 m / 0.18 m/f = 2.89` frames). Requiring `pred_hl >= 4.0` before allowing `0x` calm-pixel skipping mathematically excludes 100% of all $N$ independent moving objects (opposite-crossing pedestrians, vehicles, robotic arms) with zero object trackers, while `out_hl = 3.0` enforces an exact 2-frame Nyquist refresh ceiling.
- **Law 6 (0D Heavy Rain Backscatter Purge + Conditional Microsecond Piercing):** Separates airborne low-radiance `0D` raindrops (`norm_refl < 0.055`, `z < 3.9 m`, `y > y_ground + 0.02 m`, isolated `agree <= 1`) from `1D` thin steel poles and underground wet puddles, firing an in-frame `+1` microsecond verification pulse (honestly counted in `scene_state[0]` & `[15]`): `24.2x` rain MAE reduction (`13.05 cm` vs `316.02 cm`).
- **Law 7 (Sparse 96-Beam 77 GHz 4D Radar Projective `1/z` Glass Anchor):** Only `96` sparse radar beams per frame (`12x8` grid = `0.0046%` of 1080p) are fused on-GPU inside `scene_state[48..60]` via exact `3x3` Cramer's rule in inverse depth $q(u, v) = 1/z = a_0 + a_1 u + a_2 v$, unfolding frameless infinite tilted glass walls in $O(1)$ per pixel (`31.4x` MAE collapse: `9.27 cm` vs `291.54 cm`).

---

## Single-Encoder Closed-Loop Architecture

<p align="center">
  <img src="assets/architecture.svg" alt="GhostZero v2.0 Single-Encoder GPU Architecture" width="100%" />
</p>

- **Strictly `<= 5` storage buffers per compute pass:** 100% compliant with WebGPU default device limits on Windows, macOS, Linux, and mobile browsers without custom feature flags.
- **Fixed `1.00 MB` 3D World Surfel Hash:** `65,536 x 16 bytes` spatial hash memory for temporal disocclusion stabilization.
- **Hardware-Isolated Verification:** `gt_buf` exists exclusively in Pass 1 (sensor simulation) and Pass 5 (benchmark metric readback); Passes 2, 3, and 4 have no bind group entry for ground truth.

---

## Quickstart: Clone & Drop In Anywhere

### 1. Native Rust `wgpu` CLI (DX12 / Vulkan / Metal)

```bash
git clone https://github.com/jacksonjp0311-gif/ghostzero.git
cd ghostzero

# Check detected hardware GPU & 10 ns timestamp support
cargo run --release -- info

# Reproduce the full 1080p All-Weather benchmark + SHA-256 receipt
cargo run --release -- bench --width 1920 --height 1080 --frames 12 --pass-flags 3 --out-dir bench_1080p

# Verify the sealed hardware receipt offline
cargo run --release -- verify-receipt assets/showcase/ghostzero_gpu_bench_receipt.json
```

### 2. Pure-NumPy Python / KITTI / RealSense / ROS 2 SDK (`0.0 MB` PyTorch)

```bash
pip install -e .
pytest -q tests/test_ghostzero_py.py
```

```python
from ghostzero import GhostZeroDepthEngine, load_kitti_velodyne_bin, load_realsense_png_pair

engine = GhostZeroDepthEngine()

# Drop-in with real KITTI Velodyne .bin scans (spherical range + intensity projection)
depth_m, intensity = load_kitti_velodyne_bin("000000.bin", height=64, width=1024)
result = engine.process_frame(depth_m, intensity=intensity, radar_pts=sparse_4d_radar)

# Or drop-in with Intel RealSense / TUM 16-bit PNG depth + IR pairs
depth_rs, ir_rs = load_realsense_png_pair("depth_16bit.png", "ir_8bit.png")
clean = engine.process_frame(depth_rs, intensity=ir_rs)
```

- **ROS 2 Drop-In Bridge:** [`python/ghostzero/ros2_node.py`](python/ghostzero/ros2_node.py) provides `GhostZeroRos2Bridge` and `run_ros2_node()` for direct `sensor_msgs/Image` and `PointCloud2` integration.
- **Cross-Language Receipt Verification:**
  ```bash
  python -m ghostzero.cli verify-receipt assets/showcase/ghostzero_gpu_bench_receipt.json
  ```

### 3. Drop-In Shaders for Game & Robotics Engines

| Target | Path | Purpose |
| :--- | :--- | :--- |
| **Canonical WGSL** | [`shaders/wgsl/`](shaders/wgsl/lidar_common.wgsl) | Identical source compiled by Rust `wgpu` and Live WebGPU |
| **Vulkan / Gazebo / Ogre GLSL** | [`shaders/glsl/ghostzero_em_wltr.comp`](shaders/glsl/ghostzero_em_wltr.comp) | Standalone compute shader for `q = 1/z` EM-WLTR |
| **DX12 / Unreal / Isaac HLSL** | [`shaders/hlsl/ghostzero_perception.hlsl`](shaders/hlsl/ghostzero_perception.hlsl) | Standalone HLSL compute shader (`SM 6.0+`) |

---

## Documentation, Provenance & Honest Scope

- **Technical Paper (v2.0):** [`paper/ghostzero_paper.pdf`](paper/ghostzero_paper.pdf) | Markdown source: [`paper/GHOSTZERO_PAPER.md`](paper/GHOSTZERO_PAPER.md)
- **Claims, Provenance & Honest Limitations:** [`docs/CLAIMS_AND_SCOPE.md`](docs/CLAIMS_AND_SCOPE.md)
- **Agent Integration Skill:** [`skills/ghostzero/SKILL.md`](skills/ghostzero/SKILL.md)
- **Sealed Hardware Receipts:** [`1080p Receipt JSON`](assets/showcase/ghostzero_gpu_bench_receipt.json) | [`720p Receipt JSON`](assets/showcase/ghostzero_gpu_bench_720p_receipt.json)

## License

Released under the [MIT License](LICENSE). Built by James Jackson (`@unifiedenergy11`).
