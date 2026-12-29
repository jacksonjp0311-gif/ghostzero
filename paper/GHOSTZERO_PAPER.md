# GhostZero: Zero-Neural-Weight Real-Time GPU Multi-Path Ghost Unfolding and Closed-Loop Active Solid-State LiDAR Perception

**James Jackson** (`@unifiedenergy11`)  
*Standalone Open-Source Research Release (MIT License) | Version 1.0.0*  
Repository: `https://github.com/jacksonjp0311-gif/ghostzero` | Live WebGPU Demo: `https://jacksonjp0311-gif.github.io/ghostzero/`

---

## Abstract

Autonomous mobile robots, drones, and spatial-computing headsets face four simultaneous failure modes in real-time Time-of-Flight (ToF) and solid-state LiDAR depth streams: (1) multi-path specular ghosts on glass doors, wet asphalt puddles, and curved chrome fixtures that report illusory 4 m to 10 m holes where physical barriers exist; (2) beam-divergence flying pixels straddling foreground-background silhouettes; (3) severe grazing-angle quantization bias on tilted roadways; and (4) single-frame disocclusion noise behind fast-moving pedestrians. Conventional SDK filters (joint-bilateral, temporal SE(3) EMA) leave multi-path ghost error completely untouched (~460 cm MAE), while learned neural depth-completion networks require hundreds of megabytes of GPU VRAM, vendor-specific inference runtimes, and opaque training priors that can hallucinate geometry out of distribution.

We introduce **GhostZero v1.0.0**, a strictly **0.0 MB neural-weight**, vendor-free GPU compute perception engine built around four physical and projective laws: (1) **Radiometric-First Projective 1/z Ghost Unfolding**, combining Fresnel range-compensated intensity (`I * r^2`), IMU gravity-aligned Stokes ground closure, and 2D static coplanar frame spanning *before* any spatial filtering; (2) a **1D-Topology Convex-Straddle Flying-Pixel Gate** that snaps mixed-beam silhouette spikes without erasing thin 9 cm vertical poles; (3) **Edge-Masked Weighted Local Tangent Regression (`EM-WLTR`)** in projective inverse depth `q = 1/z`, achieving exact zero-bias plane recovery at arbitrary grazing angles; and (4) **Closed-Loop Active Solid-State Beam Steering** with workgroup-reduced hardware atomic pulse accounting strictly obeying a `<= 1.000` pulses/pixel IEC laser-safety cap and a Nyquist 2-frame refresh law. Executed in a single GPU command encoder (`<= 5` storage buffers per pass, `1.00 MB` 3D World Surfel Hash, hardware-isolated blind zero-oracle buffers) on an AMD Radeon 8060S (DX12, `10 ns` hardware `TIMESTAMP_QUERY`), GhostZero runs its full perception filter in **`2.16 ms` at `1920x1080` (`271.6 FPS` end-to-end)** and **`1.15 ms` at `1280x720` (`570.3 FPS`)**, collapsing multi-path ghost error **`32.2x` to `40.6x`** (`459.5 cm` down to `14.3 cm` at 1080p and `11.3 cm` at 720p, blind `F1 = 0.887-0.892`), reducing full-scene RMSE **`4.0x` to `4.5x`**, cutting thin-pole error **`71.9%` to `77.6%`**, and cutting flying pixels **`57.4%` to `62.2%`** at **`0.981-0.986` pulses/pixel**.

---

## 1. Introduction: The Multi-Path & Active Perception Wall

Depth sensors do not fail uniformly. On diffuse, near-normal concrete walls, modern solid-state LiDAR and indirect ToF cameras easily achieve centimeter precision. Catastrophic navigation failures occur on four minority regions that dominate robotics safety risk:

1. **Multi-Path Specular Ghosts:** When a laser pulse strikes a wet asphalt puddle, framed glass partition door, or curved chrome safety bollard, specular reflection or transmission sends the beam onward to a secondary diffuse wall or ceiling. The sensor records an extended total optical path `z_meas = t_1 + t_2` (often `4.5 m` to `12+ m` deeper than the real surface), creating a lethal phantom pit on wet floors or an invisible doorway through solid plate glass.
2. **Silhouette Flying Pixels vs Thin Obstacles:** A finite laser spot straddling a foreground pole and far background wall returns a mixed time-of-flight range floating in empty mid-air. Naive isotropic median or outlier filters suppress flying pixels only by erasing real 1-to-2 pixel thin vertical steel poles and cables.
3. **Grazing-Angle Road Bias:** At `80 deg` to `86 deg` incidence along an approaching road surface, standard Euclidean Gaussian depth filters blur across large metric range gradients `dz/dv`, distorting ground plane slopes and introducing systematic height bias.
4. **Moving-Obstacle Disocclusion Wakes:** When a pedestrian steps laterally across the field of view, freshly uncovered background pixels have zero valid temporal history and suffer maximum single-pulse range noise precisely where the planner must evaluate free space.

Solid-state optical phased arrays and programmable MEMS scanners offer an underused physical degree of freedom: **per-pixel pulse reallocation** under a fixed IEC 60825 eye-safety average power budget (`<= 1.000` mean pulses/pixel). Rather than firing one uniform pulse at every static wall pixel, a closed-loop perception engine can borrow pulses from deeply converged static regions and concentrate `2x` to `4x` pulses directly onto freshly uncovered disocclusion wakes and thin safety-pole silhouettes.

![GhostZero 1080p Comparison Grid](../assets/showcase/ghostzero_showcase_compare.webp)
*Figure 1: Native 1920x1080 bare-metal Radeon 8060S comparison. Raw 1-pulse LiDAR (top-left) and Joint-Bilateral SDK (top-right) report catastrophic 4.6 m red phantom abysses on the wet asphalt puddle, framed glass door, and chrome bollard. GhostZero v1.0 Active (bottom-left, 0.981 pulses/px, 2.16 ms filter) unfolds all three specular hazards to match exact 3D Ground Truth (bottom-right, never bound to Passes 2-4).*

---

## 2. Mathematical Formulation: The Four Blind Perception Laws

GhostZero operates strictly on raw range `z(u, v)`, raw return intensity `I(u, v)`, optional dual-echo glint `(z_1, has_dual)`, and ego-camera SE(3) pose `(R_t, t_t)`. No ground-truth buffer, scene coordinates, or neural weights are accessed.

### 2.1 Law 1: Radiometric-First Projective `1/z` Ghost Unfolding

By the radar range equation, a diffuse Lambertian surface of albedo `rho` viewed at angle `theta` returns intensity `I ~ (rho * cos(theta)) / r^2`, so the range-compensated reflectance `R_norm = I * r^2` remains tightly clustered above `0.16` across diffuse geometry. A multi-path specular reflection loses Fresnel reflectivity at the mirror interface and travels an extended path `t_1 + t_2`, driving `R_norm = I * z_meas^2` sharply below `0.135`.

Crucially, **radiometric ghost classification must execute FIRST on raw `(z, I)` before any spatial filter modifies `z`**. As proved in Section 3 (Falsification X3), running spatial outlier filtering prior to ghost detection decouples `z` from `I`, inflating ghost MAE by `7x`. GhostZero estimates the corridor ground elevation `y_imu` blindly via a 32-bin GPU histogram over high-reflectance lower-half returns, then unfolds three physical ghost classes:

- **Class 1A (Stokes Ground-Plane Closure for Wet Puddles):** Any low-reflectance return whose 3D world elevation violates the IMU ground plane (`y_world < y_imu - 0.16 m`) with a plausible forward floor intersection (`0.2 m < t_fl < 14.0 m`) is unfolded directly onto the physical ground plane `z_unfold = (y_imu - c_y) / d_y`.
- **Class 1B/1C (2D Coplanar Frame Projective `1/z` Spanning for Glass & Specular Partitions):** Direct dual-echo returns immediately lock to primary glint `z_1`. Single-echo low-reflectance interiors march outward along horizontal and vertical scanlines (resolution-invariant stride `step_px = max(1, W/160)`) to locate static high-reflectance coplanar frame anchors `(z_L, z_R)` or `(z_T, z_B)` verified by surface-normal alignment (`n_L . n_R > 0.78`) and plane distance (`|n_L . (p_R - p_L)| < 0.30 m`). Because any oblique 3D plane is **strictly affine-linear in inverse depth `q = 1/z`** across pinhole screen coordinates, exact perspective unfolding requires zero iterative solver:

$$q_{\text{unfold}} = \frac{d_R}{d_L + d_R} \cdot \frac{1}{z_L} + \frac{d_L}{d_L + d_R} \cdot \frac{1}{z_R}, \qquad z_{\text{unfold}} = \frac{1}{q_{\text{unfold}}}$$

- **Class 1D (Curved Specular Obstacles):** Low-reflectance multi-path returns exceeding surrounding anchors or corridor horizon (`z > 18 m`) scan fine-stride horizontal diffuse glints and vertical floor contact anchors to unfold curved chrome bollards cleanly.

### 2.2 Law 2: 1D-Topology + Macro-Edge Convex-Straddle Flying-Pixel Gate

In a `3x3` neighborhood of unfolded depths, let `z_min` and `z_max` denote the minimum and maximum valid neighbor ranges, `agree` the count of neighbors within `0.30 m` of center `z_c`, and `fg_sup` the count of foreground neighbors within `0.28 m` of `z_min`. A mixed-beam flying pixel lies strictly inside the convex hull of a macroscopic depth jump:

$$(z_{\max} - z_{\min} > 0.95\text{ m}) \;\land\; (\text{fg\_sup} \ge 2) \;\land\; (z_{\min} + 0.30 < z_c < z_{\max} - 0.30) \;\land\; (\text{agree} \le 1)$$

Detected straddlers snap conservatively to the foreground boundary `z_min` (robotics collision safety). Isolated 0D spikes (`agree <= 1`) are median-replaced **only if** they fail the 1D vertical-continuity lock (`|z_up - z_c| < 0.55` or `|z_down - z_c| < 0.55` with `z_c < z_max - 0.50`), preserving thin 1-to-2 pixel vertical `9 cm` safety poles completely intact.

### 2.3 Law 3: Edge-Masked Weighted Local Tangent Regression (`EM-WLTR`) in `q = 1/z`

Under perspective projection `p(u, v) = z(u, v) * K^{-1} [u, v, 1]^T`, substituting into any 3D plane equation `n^T p = d` yields:

$$q(u, v) = \frac{1}{z(u, v)} = \frac{n^T K^{-1} [u, v, 1]^T}{d} = a_0 + a_1 \Delta u + a_2 \Delta v$$

Every planar road, ramp, wall, or glass barrier is **identically linear in `q(u, v) = 1/z`** regardless of grazing angle. GhostZero solves the weighted `3x3` normal equations in `q`-space over a `5x5` stencil via exact analytical Cramer's rule with Tikhonov ridge `0.01` (stabilizing rank-1 thin poles) and a **pure metric discontinuity cutoff** mapped into `q`-space (`|dq| <= 0.50 / z_c^2`, Gaussian scale `sigma_q = 0.24 / z_c^2`). On noiseless `84 deg` grazing road planes, `EM-WLTR` achieves `< 10^{-4} m` bias (verified by CPU unit test `test_projective_inverse_depth_grazing_plane_exact`).

### 2.4 Law 4: Closed-Loop Active Solid-State Beam Steering & Nyquist Refresh

Pass 0 forward-splats the previous frame via lock-free 32-bit `atomicMin` z-buffering `(z_q << 16 | hl_q << 2 | ghost << 1 | dyn)`, shifting blindly tracked moving bodies by their GPU-estimated SE(3) velocity `(dv_x, dv_z)` while marking a dilated `old_dyn_mask` wake. Pass 0c allocates pulses per pixel:
- **`4x` pulses:** freshly uncovered moving-object disocclusion wakes (`was_old_dyn && !pred_dyn`);
- **`2x` pulses:** high-gradient obstacle silhouettes and thin safety poles (`|z_nbr - pred_z| > 0.50 m`);
- **`0x` pulses:** 1x1 interleaved blue-noise skipping (`p_skip` closed-loop PI controller) strictly restricted to converged static background walls (`hl >= 2.0`) **outside** the blind `0.95 m` 3D moving-body safety envelope.

Two mathematical stability invariants prevent any temporal wake smear on skipped pixels: (a) **Nyquist 2-Frame Refresh** (`out_hl = 1.0` on every `0x`-skipped pixel guarantees no pixel is ever skipped on two consecutive frames); and (b) **Measured 3x3 Consistency Gate** (if a skipped pixel disagrees by `> 0.35 m` with the median of its `>= 3` freshly measured `3x3` neighbors, it snaps immediately to the measured median). A workgroup-reduced hardware `atomicAdd` verifies exact mean pulses/pixel every frame.

---

## 3. Four Honest Empirical Falsifications

Across eight blind zero-oracle lab iterations prior to locking the WGSL shaders, four mathematically appealing hypotheses were built, benchmarked on identical multi-path sequences, and rigorously falsified:

| Rejected Hypothesis | Measured Failure Mode | Verified Metric Regression | GhostZero Replacement |
| :--- | :--- | :--- | :--- |
| **X1. Grazing Ray-Plane Extrapolation** (`z + dp.n / d.n`) | Single-frame normal noise blows up `1/cos(theta)` on far roads | Road MAE worsened to `20.38 cm` vs `15.46 cm` bilateral | Law 3: Projective `q = 1/z` `EM-WLTR` (`6.01 cm` Road MAE) |
| **X2. Naive Isotropic 3x3 Outlier Filter** | Cannot distinguish 1-2 px vertical steel poles from 0D flying spikes | Erased `9 cm` safety pole (`102.75 cm` MAE!) | Law 2: 1D-Topology + Convex-Straddle Gate (`5.46 cm` Pole MAE) |
| **X3. Spatial Filtering Before Ghost Check** | Median/bilateral shifts `z` while `raw_int` stays raw, breaking `I * r^2` | Ghost MAE degraded `7x` (`93.55 cm` vs `13.48 cm`) | Law 1: Radiometric-First Ghost Unfolding on raw `(z, I)` |
| **X4. Log-Depth Bilateral (`log z` Kernel)** | Smooth range compression ignores specular reflection physics | Ghost MAE `480.15 cm`, Fly `8.50%` (`0%` recovery) | Laws 1 + 2 + 3 unified pipeline (`14.26 cm` Ghost MAE) |

![GhostZero Architecture Diagram](../assets/architecture.svg)
*Figure 2: Single-encoder closed-loop GPU architecture. Every compute pass stays within 5 storage buffers (100% WebGPU default compliant), isolates ground truth strictly inside Pass 1, and shares canonical WGSL identically across native Rust wgpu and browser WebGPU.*

---

## 4. Bare-Metal 1080p & 720p Radeon 8060S Experimental Results

All benchmarks executed natively via `ghostzero.exe bench` on an **AMD Radeon(TM) 8060S Graphics** GPU (`wgpu 24`, DX12 backend, `10.00 ns` hardware `TIMESTAMP_QUERY`, `12` frames blind SE(3) ego-motion, `0.0 MB` neural weights, `1.00 MB` 3D World Surfel Hash). Every result is sealed into canonical SHA-256 receipts verifiable offline in both Rust and Python.

### Table 1: Full HD `1920x1080` Bare-Metal Scoreboard (`2.07M` rays/frame, Receipt `4836ba947af7612c`)

| Method | Pulses/px | RMSE (cm) | Disocc (cm) | Fly (%) | Thin Pole (cm) | Ghost MAE (cm) | Blind F1 | Road (cm) | Filter (ms) | End-to-End FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0_raw_1pulse_lidar` | `1.0000` | `173.80` | `176.16` | `2.46%` | `22.84` | `459.70` | `0.000` | `17.25` | `0.36` | `870.4` |
| `1_joint_bilateral_sdk` | `1.0000` | `173.52` | `175.11` | `1.62%` | `19.40` | `459.51` | `0.000` | `14.27` | `0.37` | `894.2` |
| `2_temporal_se3_ego_warp` | `1.0000` | `173.75` | `176.19` | `2.40%` | `21.81` | `459.71` | `0.000` | `16.28` | `0.52` | `776.2` |
| **`3_ghostzero_passive_1pulse`** | **`1.0000`** | **`31.71`** | **`28.93`** | `0.92%` | `8.55` | **`13.10`** | **`0.899`** | `6.56` | `2.66` | `247.5` |
| **`4_ghostzero_active_closed_loop`** | **`0.9812`** | **`42.95`** | `77.30` | **`0.69%`** | **`5.46`** | **`14.26`** | **`0.887`** | **`6.01`** | **`2.16`** | **`271.6`** |

### Table 2: HD `1280x720` Bare-Metal Scoreboard (`0.92M` rays/frame, Receipt `a493bb86a85b65b8`)

| Method | Pulses/px | RMSE (cm) | Disocc (cm) | Fly (%) | Thin Pole (cm) | Ghost MAE (cm) | Blind F1 | Road (cm) | Filter (ms) | End-to-End FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_joint_bilateral_sdk` | `1.0000` | `173.78` | `174.48` | `1.88%` | `24.34` | `459.91` | `0.000` | `14.25` | `0.19` | `2041.2` |
| **`3_ghostzero_passive_1pulse`** | **`1.0000`** | **`32.20`** | **`29.80`** | `0.96%` | `9.60` | `12.27` | **`0.900`** | `6.69` | **`1.11`** | **`607.0`** |
| **`4_ghostzero_active_closed_loop`** | **`0.9861`** | **`38.65`** | **`47.44`** | **`0.71%`** | **`5.46`** | **`11.32`** | **`0.892`** | **`5.90`** | **`1.15`** | **`570.3`** |

![GhostZero 1.5m Lethal Error Heatmap](../assets/showcase/ghostzero_error_heatmap.webp)
*Figure 3: 1.5 m lethal metric error comparison at 1920x1080. Bright yellow denotes >= 1.5 m depth error. Joint-Bilateral SDK (left) saturates completely across the wet puddle, framed glass door, and chrome bollard; GhostZero Active (right) collapses multi-path ghost MAE by 32.2x at 1080p and 40.6x at 720p.*

![GhostZero Active Beam Steering and Shaded 3D Phosphor Surface](../assets/showcase/ghostzero_beam_and_3d.webp)
*Figure 4: Left: Live active solid-state beam map (0.9812 pulses/px) concentrating 4x gold pulses onto the pedestrian wake and 2x cyan pulses onto the 9 cm steel pole while borrowing 0x blue-noise skips from static walls. Right: Shaded 3D phosphor depth contours showing solid continuous surface recovery across the unfolded wet puddle and glass partition.*

### 4.1 Passive vs Active Deployment Tradeoff

Tables 1 and 2 transparently highlight a practical deployment choice:
- **Fixed-scan spinning LiDAR & RGB-D cameras (`mode = 3` Passive, `1.0000` pulse):** Delivers the lowest full-scene RMSE (`31.71 cm` at 1080p, `5.5x` cut) and lowest disocclusion MAE (`28.93 cm`, `6.1x` cut) because zero pixels are skipped.
- **Programmable solid-state LiDAR (`mode = 4` Active, `0.9812` pulses):** Uses `1.9%` fewer total laser pulses than passive 1-pulse scanning yet delivers **`36%` better thin-pole accuracy (`5.46 cm` vs `8.55 cm`)**, **`25%` fewer flying pixels (`0.69%` vs `0.92%`)**, **cleaner grazing roads (`6.01 cm` vs `6.56 cm`)**, and **`19%` faster 1080p GPU filter latency (`2.16 ms` vs `2.66 ms`)** thanks to the 0-pulse calm fast path in Pass 2.

---

## 5. Cross-Engine Adoption, Scope, and Limitations

GhostZero ships ready for immediate drop-in adoption across five runtimes with zero PyTorch or vendor lock-in:
1. **Native Rust `wgpu` (`src/`):** Cross-platform DX12, Vulkan, and Metal compute CLI + receipt sealer.
2. **Zero-Install Live WebGPU (`docs/`):** Runs the exact same WGSL compute shaders directly inside Chrome/Edge/Safari (`78 FPS` verified live via CDP at `960x540` with `0` console errors and `0` failed requests).
3. **Pure-NumPy Python / ROS 2 / RealSense SDK (`python/ghostzero/`):** Stateful `GhostZeroDepthFilter` accepting `(depth_m, intensity, pose_4x4, K)` and returning `(depth_m, ghost_mask, flying_mask, beam_priority, telemetry)`, verified by 5 CPU unit tests (`0.0 MB` GPU VRAM).
4. **Drop-In GLSL & HLSL Compute Shaders (`shaders/glsl/`, `shaders/hlsl/`):** Direct integration into Vulkan, ROS 2 / Gazebo, Godot 4, DX12, NVIDIA Isaac Sim, Unreal Engine 5, and Unity.

**Honest Boundaries:** As documented in `docs/CLAIMS_AND_SCOPE.md`, v1.0.0 is evaluated on a physically modeled multi-path testbed rather than certified public autonomous-driving benchmarks (KITTI / Waymo / nuScenes). Frameless infinite mirrors spanning 100% of the field of view with zero static coplanar frame anchors and zero dual-echo glint remain physically unobservable from single-wavelength ToF range alone.

---

## 6. Conclusion & Cryptographic Reproducibility

By pairing radiometric-first multi-path physics with projective `1/z` geometry, 1D-pole topology protection, and Nyquist-refreshed closed-loop active beam steering, **GhostZero v1.0.0** demonstrates that real-time 1080p LiDAR and RGB-D perception can collapse multi-path glass, wet-asphalt, and chrome ghost errors by **`32.2x` to `40.6x`** in **`2.16 ms`** with **`0.0 MB` of neural weights**. Every hardware claim in this paper can be independently audited offline using `ghostzero verify-receipt` (Rust) or `ghostzero-py verify-receipt` (Python) against the sealed SHA-256 receipts committed in `assets/showcase/`.
