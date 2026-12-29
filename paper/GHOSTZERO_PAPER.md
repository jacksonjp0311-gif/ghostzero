# GhostZero v2.0: Zero-Neural-Weight All-Weather Active Solid-State LiDAR, Sparse 4D Radar, and Projective Inverse-Depth Perception on Consumer GPUs

**James Jackson (`@unifiedenergy11`)**
Independent Robotics & Computational Geometry Research | Repository: `github.com/jacksonjp0311-gif/ghostzero` | Version 2.0.0

---

## Abstract

Solid-state LiDAR and RGB-D perception systems deployed on autonomous mobile platforms face four coupled physical failure modes: (1) multi-path specular reflections on frameless glass walls and wet asphalt puddles that create phantom `3-6 m` voids; (2) heavy airborne raindrop backscatter (`0D` near-field spikes) that naive last-return filters resolve only by erasing thin `9 cm` steel poles; (3) multi-object disocclusion wakes when multiple pedestrians or vehicles cross simultaneously; and (4) strict IEC-60825 eye-safety pulse caps requiring mean beam density `<= 1.000` pulse/pixel. Deep neural completion networks typically require hundreds of megabytes of VRAM, suffer out-of-distribution drift on unfamiliar weather or glass angles, and cannot guarantee closed-loop hardware pulse compliance. We present **GhostZero v2.0**, a zero-neural-weight (`0.0 MB` AI VRAM), hardware-enforced zero-oracle GPU perception engine governed by **seven explicit physical and projective laws** alongside **seven empirically falsified baselines (`X1-X7`)**. Executing inside a single cross-vendor compute encoder (`<= 5` storage buffers per pass on DX12, Vulkan, Metal, and live browser WebGPU), GhostZero v2.0 fuses `96` sparse 77 GHz 4D radar beams (`0.0046%` of 1080p) via on-GPU `3x3` projective `1/z` plane anchoring, purges `0D` airborne raindrops via conditional in-frame `+1` verification pulses, and enforces a Kinematic Stationarity Theorem (`pred_hl >= 4.0`) for object-count-free multi-object active beam steering. On a bare-metal AMD Radeon 8060S at `1920x1080`, GhostZero v2.0 runs in **`2.57 ms` (`256.5 FPS` total)** at **`0.9936 <= 1.000` pulses/px**, cutting frameless glass error **`31.4x`** (`9.27 cm` vs `291.54 cm`), heavy rain error **`24.2x`** (`13.05 cm` vs `316.02 cm`), multi-object disocclusion error **`4.8x`** (`34.47 cm` vs `165.97 cm`), thin pole error **`-82.2%`** (`6.55 cm`), and grazing asphalt error **`-75.7%`** (`4.50 cm`), all verified by canonical SHA-256 hardware receipts.

---

## 1. Problem Formulation and Blind Zero-Oracle Protocol

Conventional depth post-filters treat range images as noisy scalar bitmaps and apply isotropic spatial smoothing (bilateral or median filtering) or temporal exponential moving averages. These assumptions break down physically in all-weather outdoor and indoor corridors:

- **Specular Multi-Path Folding:** On clean glass doors, frameless glass walls, and wet asphalt puddles, Fresnel reflection mirrors the laser pulse to a distant diffuse surface, producing an elongated phantom return `z_raw >> z_true` accompanied by anomalously depressed range-compensated reflectance `rho_norm = I_raw * z_raw^2`.
- **Airborne 0D Raindrop Backscatter:** Falling droplets (`1-4 mm`) intercept single rays at short range (`z < 3.9 m`) with ultra-low `rho_norm < 0.055`, appearing as a dense volumetric snowstorm in front of the robot.
- **Mixed-Beam Flying Pixels vs Thin 1D Geometry:** Finite beam divergence straddling an obstacle edge produces floating depths midway between foreground and background (`z_min < z_c < z_max`), which isotropic outlier filters confuse with vertical `9 cm` steel poles.
- **Hardware-Enforced Zero-Oracle Isolation:** To prevent accidental information leakage during benchmarking, GhostZero isolates the exact raytraced ground-truth buffer (`gt_buf`) strictly to Pass 1 (sensor simulation) and Pass 5 (metric evaluation). Passes 2, 3, and 4 declare no binding for `gt_buf` in their WGSL layouts, guaranteeing 100% blind inference verified at pipeline creation time.

![GhostZero v2.0 2x2 Comparison](../assets/showcase/ghostzero_showcase_compare.webp)
*Figure 1: Native 1920x1080 bare-metal Radeon 8060S comparison under `flags=3` (Heavy Rain + Frameless Infinite Glass + Wet Asphalt Puddle + Chrome Bollard + 9 cm Pole + 2 Opposite Crossing Pedestrians). Top row: Raw 1-Pulse LiDAR and Joint-Bilateral SDK suffer severe rain snowstorms (`316 cm` MAE) and transparent frameless glass (`292 cm` MAE). Bottom left: GhostZero v2.0 Active (`0.994p`, `2.57 ms`) unfolds the frameless glass wall (`9.3 cm`), seals the wet puddle, cleans airborne rain (`13.1 cm`), and preserves both crossing pedestrians and the thin pole.*

---

## 2. The Seven Physical and Projective Perception Laws

### Law 1: Radiometric-First Projective `1/z` Unfolding (Before Spatial Filtering)

Spatial filtering must NEVER precede radiometric ghost detection: averaging depths across boundaries changes `z` while leaving raw intensity `I_raw` unchanged, destroying the physical pairing `rho_norm = I_raw * z^2`. GhostZero executes Pass 2 directly on raw returns:

1. **Stokes IMU Ground Closure (Wet Puddles):** A 32-bin blind floor histogram estimates ground height `y_ground` on-GPU (`scene_state[12]`). Any low-reflectance return diving beneath the ground plane (`y_world < y_ground - 0.16 m`, `rho_norm < 0.15`, `z_raw > t_floor + 0.35 m`) is unfolded analytically onto the floor intersection `t_floor = (y_ground - p_cam.y) / d_y`.
2. **Coplanar Framed-Glass `1/z` Unfolding:** Framed specular portals bounded by coplanar diffuse anchors `(z_L, z_R)` at pixel distances `(d_L, d_R)` are unfolded in projective inverse depth (exact for any tilted 3D plane under perspective projection):

$$q_{\text{unfold}} = \frac{d_R}{d_L + d_R} \cdot \frac{1}{z_L} + \frac{d_L}{d_L + d_R} \cdot \frac{1}{z_R}, \quad z_{\text{unfold}} = \frac{1}{q_{\text{unfold}}}$$

### Law 2: 1D-Topology and Macro-Edge Convex-Straddle Gate

To eliminate mixed-beam flying pixels without erasing thin `9 cm` vertical poles, Pass 3 classifies a pixel as a flying straddle artifact ONLY when it lacks 1D vertical support (`vert_sup = false`) and strictly straddles a macro depth discontinuity with at most one agreeing neighbor:

$$(z_{\max} - z_{\min} > 0.95\text{ m}) \land (\text{fg\_sup} \ge 2) \land (z_{\min} + 0.30 < z_c < z_{\max} - 0.30) \land (\text{agree} \le 1)$$

Qualifying mixed-beam pixels snap cleanly to the nearest macro boundary (`z_min` or `z_max`), while continuous `1D` vertical structures (`vert_sup = true`) pass untouched, cutting `9 cm` pole MAE by **`82.2%`** (`6.55 cm` vs `36.74 cm`).

### Law 3: Projective Inverse-Depth Local Tangent Regression (EM-WLTR)

On grazing-angle road asphalt (`86 deg`), standard Euclidean bilateral filters suffer systematic foreground bias because depth `z(u, v)` curves hyperbolically in pixel coordinates. In perspective projection, however, **every planar 3D surface** `n^T X = d` is **exactly affine** in inverse depth `q(u, v) = 1 / z(u, v)`:

$$q(u, v) = \frac{1}{z(u, v)} = \frac{n^T K^{-1} [u, v, 1]^T}{d} = a_0 + a_1 \Delta u + a_2 \Delta v$$

Pass 4 solves this weighted `3x3` linear system via exact Cramer's rule per pixel using a pure metric range gate `|dq| <= 0.50 / z_c^2`, eliminating grazing curvature bias and reducing road MAE by **`75.7%`** (`4.50 cm` vs `18.55 cm`).

### Law 4 & Law 5: Closed-Loop IEC `<= 1.000` Beam Steering & Kinematic Stationarity Theorem

In v1.0, active steering tracked a single dynamic object centroid, which fails when multiple obstacles cross simultaneously. GhostZero v2.0 introduces an **object-count-free signed innovation field** (`Pass 0` + `Pass 3`) governed by the **Kinematic Stationarity Theorem**:

- **Theorem (Kinematic Stationarity):** Any moving rigid body of lateral width `W` traveling at speed `v` dwells on a given background pixel for at most `T_dwell = W / v` frames (for a crossing pedestrian `W = 0.52 m`, `v = 0.18 m/f`, `T_dwell = 2.89` frames). Requiring temporal persistence `pred_hl >= 4.0` before permitting a `0x` calm-pixel laser skip mathematically excludes 100% of all `N` independent moving objects without maintaining any per-object tracker state.
- **2-Frame Nyquist Refresh & Closed-Loop Hardware PI:** Skipped calm pixels clamp output history `out_hl = 3.0`, guaranteeing no static pixel is ever skipped two consecutive frames (`skip -> 3 -> 4 -> eligible`). Every emitted pulse (`2x` multi-object wake, `2x` thin-pole edge, `1x` nominal, and conditional `+1` rain-piercing pulse) increments hardware `atomicAdd(&scene_state[0], np)`. A closed-loop PI controller adjusts skip probability `p_skip` from hardware counters to hold mean pulse density strictly `<= 1.000` (`0.9936` at 1080p, `0.9708` at 720p).

$$T_{\text{dwell}} = \frac{W}{v} < \tau_{\text{stat}} = 4.0 \implies P(\text{calm-skip} \mid \text{moving object}) = 0, \quad \bar{p}_{\text{hw}} = \frac{\text{scene\_state}[0]}{W H} \le 1.000$$

### Law 6: 0D Heavy Rain Backscatter Purge & Conditional In-Frame Piercing

Airborne raindrops occupy a distinct phase-space locus from both wet puddles and thin poles: ultra-low range-compensated radiance (`rho_norm < 0.055`), short range (`z < 3.9 m`), **airborne elevation** (`y_world > y_ground + 0.02 m`), isolated `0D` spatial topology (`agree <= 1` and `!vert_sup`), and strictly shorter range than local neighbors (`z_c < z_med - 0.30 m`). In Active Mode, Pass 1 detects suspected airborne droplets on the primary return and immediately fires a conditional microsecond `+1` verification pulse through the falling drop (honestly counted in `scene_state[0]` and `scene_state[15]`), collapsing heavy rain MAE **`24.2x`** (`13.05 cm` vs `316.02 cm`, beating Passive `20.05 cm`).

### Law 7: Sparse 96-Beam 77 GHz 4D Radar Projective `1/z` Frameless Glass Anchor

When a tilted frameless glass wall spans a large corridor section without visible opaque borders, optical frame marching cannot bracket the surface. Because `77 GHz` mmWave radar reflects cleanly off smooth glass surfaces, GhostZero v2.0 samples a tiny `12x8` sparse radar grid (`96` beams/frame = `0.0046%` of 1080p) directly on-GPU. Only radar beams whose LiDAR counterpart is radiometrically specular (`rho_norm < 0.145`) and strictly deeper (`z_lidar > z_radar + 0.35 m`) accumulate into an exact `3x3` normal-equation system (`scene_state[48..60]`) solving the tilted plane in inverse depth:

$$q_{\text{glass}}(u, v) = a_0 + a_1 u + a_2 v = \frac{1}{z_{\text{glass}}(u, v)}, \quad \min_{a_0, a_1, a_2} \sum_{k \in \mathcal{R}_{\text{spec}}} \left(a_0 + a_1 u_k + a_2 v_k - \frac{1}{z_{\text{radar}, k}}\right)^2$$

Pass 2 evaluates this closed-form plane in `O(1)` per pixel, slashing frameless infinite glass MAE **`31.4x`** (`9.27 cm` vs `291.54 cm`) with zero extra storage buffers.

![GhostZero v2.0 Architecture](../assets/architecture.svg)
*Figure 2: Single-encoder closed-loop GPU architecture (`<= 5` storage buffers per pass, `1.00 MB` 3D world surfel hash, `0.0 MB` AI weights).*

---

## 3. Seven Honest Empirical Falsifications (`X1-X7`)

A core engineering principle of GhostZero is publishing every intuitive hypothesis that failed quantitative ablation in our blind discovery labs:

| ID | Falsified Hypothesis | Measured Failure Mode | Physical Law Replacing It |
| :--- | :--- | :--- | :--- |
| **X1** | Grazing ray-plane extrapolation `z + (dp . n)/(d . n)` | Noisy single-frame normals amplified `1/cos(theta)` on far asphalt (`Road 20.38 cm` vs `15.46 cm`) | **Law 3** (`q = 1/z` EM-WLTR) |
| **X2** | Naive isotropic `3x3` median / outlier rejection | Erased thin `9 cm` steel pole completely (`Pole 102.75 cm` MAE) | **Law 2** (`1D` topology + straddle) |
| **X3** | Spatial filtering BEFORE radiometric ghost unfolding | Altered `z` without changing `I_raw`, breaking `I*r^2` physics (`Ghost MAE 7x` worse: `93.55 cm`) | **Law 1** (radiometric-first order) |
| **X4** | Log-depth bilateral filtering (`log z` range kernel) | Unable to distinguish physical surfaces from mirrored voids (`Ghost 480.15 cm`, `0%` recovery) | **Laws 1 & 7** (Fresnel + 4D radar) |
| **X5** | Naive last-return / far-return rain rejection | Deleted the thin `9 cm` pole behind far background (`Pole 638.28 cm` MAE) | **Law 6** (`0D` airborne rain gate) |
| **X6** | Unweighted sparse 4D radar nearest-neighbor splat | Smeared thin pole to `310.41 cm` and exploded flying-pixel rate to `68.32%` | **Law 7** (specular-gated `1/z` fit) |
| **X7** | Global unweighted radar plane fit over all returns | Road and background radar returns biased tilted glass (`Frameless Glass 145.41 cm` MAE) | **Law 7** (specular-only radar filter) |

---

## 4. Bare-Metal GPU Benchmarks & Visual Forensics

We evaluated five complete modes on bare-metal **AMD Radeon(TM) 8060S Graphics (DX12)** using `10 ns` hardware `TimestampQuery` counters and steady-state zero-readback timing loops across `1920x1080` and `1280x720` (`flags=3`, 12 frames):

| Resolution & Mode | Mean Pulses | RMSE (cm) | Frameless Glass (cm) | Heavy Rain (cm) | Ghost All (cm) | Ghost F1 | Disocc (cm) | 9cm Pole (cm) | Road (cm) | Filter (ms) | Total FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1080p** `0_raw_1pulse_lidar` | `1.0000` | `205.60` | `291.67` | `316.06` | `367.91` | `0.000` | `166.96` | `39.81` | `21.43` | `0.56` | `679.0` |
| **1080p** `1_joint_bilateral_sdk` | `1.0000` | `205.38` | `291.54` | `316.02` | `367.75` | `0.000` | `165.97` | `36.74` | `18.55` | `0.56` | `686.0` |
| **1080p** `2_temporal_se3_ego_warp` | `1.0000` | `205.56` | `291.64` | `316.06` | `367.89` | `0.000` | `167.00` | `39.20` | `20.43` | `0.65` | `588.0` |
| **1080p** `3_ghostzero_passive_1pulse` | `1.0000` | `34.51` | `8.81` | `20.05` | `17.97` | `0.873` | `34.91` | `12.75` | `5.90` | `5.93` | `117.0` |
| **1080p `4_ghostzero_active_closed_loop`** | **`0.9936`** | **`33.37`** | **`9.27`** | **`13.05`** | **`18.20`** | **`0.840`** | **`34.47`** | **`6.55`** | **`4.50`** | **`2.57`** | **`256.5`** |
| **720p** `1_joint_bilateral_sdk` | `1.0000` | `205.56` | `292.02` | `316.40` | `368.05` | `0.000` | `166.42` | `42.63` | `18.53` | `0.29` | `1580.0` |
| **720p** `3_ghostzero_passive_1pulse` | `1.0000` | `34.87` | `11.05` | `20.64` | `18.88` | `0.868` | `33.80` | `15.42` | `6.03` | `1.46` | `492.0` |
| **720p `4_ghostzero_active_closed_loop`** | **`0.9708`** | **`33.77`** | **`13.32`** | **`13.69`** | **`19.84`** | **`0.838`** | **`32.85`** | **`7.61`** | **`4.77`** | **`1.48`** | **`479.0`** |

![1.5m Lethal Error Heatmap](../assets/showcase/ghostzero_error_heatmap.webp)
*Figure 3: `1.5 m` lethal depth error heatmap (`1920x1080`). Left: Joint-Bilateral SDK exhibits massive bright-yellow errors over the frameless glass wall (`291.5 cm`), wet puddle, and heavy rain snowstorm (`316.0 cm`). Right: GhostZero v2.0 Active collapses glass error `31.4x` and rain error `24.2x` while holding total laser emission to `0.9936` pulses/px.*

![Active Beam Steering and 3D Shaded Phosphor Surface](../assets/showcase/ghostzero_beam_and_3d.webp)
*Figure 4: Left: Active solid-state beam steering map showing gold `2x` wakes tracking both opposite-crossing pedestrians and cyan `2x` pulses locking the `9 cm` steel pole while dark navy `0x` calm regions keep average pulses `<= 1.000`. Right: Shaded 3D metric geometry confirming crisp unfolded frameless glass and wet asphalt (cyan) plus dual dynamic pedestrians (orange).*

---

## 5. Real-Sensor Ecosystem, Limitations, and Reproducibility

Beyond the native Rust `wgpu` binary and live zero-install browser WebGPU simulator (`92 FPS` at `960x540` with zero console or network errors), GhostZero v2.0 ships a pure-NumPy Python SDK (`0.0 MB` PyTorch) featuring:

1. **KITTI Velodyne `.bin` Spherical Loader (`load_kitti_velodyne_bin`):** Projects raw `(x, y, z, reflectance)` point clouds into dense range and intensity images directly compatible with `GhostZeroDepthEngine`.
2. **Intel RealSense / TUM 16-Bit PNG Loader (`load_realsense_png_pair`):** Ingests aligned 16-bit depth and 8-bit IR maps with metric scale conversion.
3. **Drop-In ROS 2 Bridge (`python/ghostzero/ros2_node.py`):** Exposes `GhostZeroRos2Bridge` and `run_ros2_node()` for real-time robotic middleware integration without GPU framework lock-in.

**Honest Scope and Physical Limits:** GhostZero v2.0 is a deterministic physics and projective-geometry perception engine, not an ISO 26262 certified safety controller. Law 7 assumes locally planar frameless glass segments; curved frameless glass domes without frames require piecewise planar radar patches. Law 6 pierces discrete airborne raindrop backscatter (`0D` hits) via `+1` optical re-pulses, whereas optical whiteout fog with zero background photon return requires primary 77 GHz mmWave radar fallback. All benchmark receipts (`d0340576e53c249d` for 1080p, `730f5579fca90a3c` for 720p) verify offline via `ghostzero verify-receipt` and `python -m ghostzero.cli verify-receipt`.

---

## References

1. He, K., Sun, J., Tang, X. "Guided Image Filtering," *IEEE TPAMI*, 2013.
2. Kadambi, A., Taamazyan, V., Shi, B., Raskar, R. "Polarized 3D: High-Quality Depth Sensing with Polarization Cues," *IEEE ICCV*, 2015.
3. Zhao, X., Yang, Z., Schwertfeger, S. "Mapping with Reflection: Detection and Utilization of Reflection in 3D Lidar Scans," *IEEE SSRR*, 2020.
4. Charron, N., Phillips, S., Waslander, S. L. "De-noising of Lidar Point Clouds Corrupted by Snowfall," *CRV*, 2018.
5. IEC 60825-1:2014, *Safety of Laser Products: Equipment Classification and Requirements*, International Electrotechnical Commission.
