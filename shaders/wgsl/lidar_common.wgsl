// ============================================================================
// GhostZero v2.0.0 - Shared All-Weather Multi-Object LiDAR + Sparse 4D Radar
// Zero neural weights (0.0 MB AI VRAM). 1.00 MB Dual-Counter 3D World Hash.
// Shared identically by native Rust wgpu (DX12/Vulkan/Metal) & live WebGPU!
// ============================================================================

const PI: f32 = 3.14159265359;
const HASH_SIZE: u32 = 65536u;
const HASH_MASK: u32 = 65535u;
const HASH_CELL: f32 = 0.16;
const HASH_FP: f32 = 256.0;

// scene_state atomic u32 layout (64 u32 = 256 bytes):
//  [0] total_pulses    [1] disocc_px     [2] edge_px        [3] calm_px
//  [4] dyn_x_acc_u32   [5] dyn_z_acc_u32 [6] dyn_cnt        [7] prev_dyn_x_u32
//  [8] prev_dyn_z_u32  [9] prev_dyn_cnt  [10] est_dvx_u32   [11] est_dvz_u32
//  [12] y_ground_u32   [13] dyn_y_acc    [14] dyn_cy_u32    [15] extra_rain_pulses
//  [16..47] 32-bin IMU gravity-aligned ground-height histogram (y in [-1.2, +0.4], 5cm bins!)
//  [48..56] Sparse 4D mmWave Radar 3x3 normal eq accumulators (S00, S01, S02, S11, S12, S22, B0, B1, B2)
//  [57..60] Solved projective 1/z frameless-glass plane (a0_u, a1_u, a2_u, has_plane)
const DYN_BIAS: f32 = 16.0;
const DYN_SCALE: f32 = 1024.0;
const RAD_SCALE: f32 = 4096.0;
const RAD_COEF_BIAS: f32 = 4.0;
const RAD_COEF_SCALE: f32 = 8192.0;

struct Uniforms {
    width: u32,
    height: u32,
    frame_idx: u32,
    mode: u32,        // 0=Raw, 1=JointBilateral, 2=TemporalSE3, 3=GhostZeroPassive, 4=GhostZeroActive, 5=GT
    time_val: f32,
    dt_step: f32,
    p_skip: f32,
    view_mode: u32,   // 0=TurboDepth, 1=Error1.5m, 2=ActiveBeamMap, 3=GhostMaskOverlay, 4=Shaded3D
    cam_yaw: f32,
    cam_pitch: f32,
    cam_dist: f32,
    split_x: f32,
    pass_flags: u32,  // bit0 (1u): Heavy Rain/Fog + Law 6 Piercing | bit1 (2u): Frameless Glass + Law 7 Radar
    pad0: u32,
    pad1: u32,
    pad2: u32,
};

struct CamBasis {
    pos: vec3<f32>,
    fwd: vec3<f32>,
    right: vec3<f32>,
    up: vec3<f32>,
    tan_half_fov: f32,
};

struct HitInfo {
    t: f32,
    oid: u32,
    normal: vec3<f32>,
    is_spec: bool,
};

fn pcg_u32(v_in: u32) -> u32 {
    let state = v_in * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand_f32(seed: ptr<function, u32>) -> f32 {
    *seed = pcg_u32(*seed);
    return f32(*seed) * (1.0 / 4294967296.0);
}

fn rand_gauss(seed: ptr<function, u32>) -> f32 {
    let u1 = max(1e-6, rand_f32(seed));
    let u2 = rand_f32(seed);
    return sqrt(-2.0 * log(u1)) * cos(2.0 * PI * u2);
}

fn ign_blue(x: u32, y: u32, f: f32) -> f32 {
    let px = f32(x) + 5.588238 * f;
    let py = f32(y) + 5.588238 * f;
    return fract(52.9829189 * fract(0.06711056 * px + 0.00583715 * py));
}

fn get_rover_camera(t_val: f32, yaw_off: f32, pitch_off: f32, dist_off: f32) -> CamBasis {
    var cb: CamBasis;
    let cx = 0.14 * sin(t_val * 0.28);
    let cy = 1.15;
    let cz = 4.35 - 0.18 * t_val + dist_off;
    let yaw = 0.05 * sin(t_val * 0.22) + yaw_off;
    let pitch = clamp(-0.10 + pitch_off, -0.55, 0.35);
    cb.pos = vec3<f32>(cx, cy, cz);
    cb.fwd = normalize(vec3<f32>(sin(yaw) * cos(pitch), sin(pitch), -cos(yaw) * cos(pitch)));
    cb.right = normalize(cross(cb.fwd, vec3<f32>(0.0, 1.0, 0.0)));
    cb.up = normalize(cross(cb.right, cb.fwd));
    cb.tan_half_fov = tan(radians(34.0));
    return cb;
}

fn ray_dir_for_pixel(x: u32, y: u32, w: u32, h: u32, cb: CamBasis) -> vec3<f32> {
    let aspect = f32(w) / f32(h);
    let ndc_x = ((f32(x) + 0.5) / f32(w)) * 2.0 - 1.0;
    let ndc_y = 1.0 - ((f32(y) + 0.5) / f32(h)) * 2.0;
    return normalize(cb.fwd + ndc_x * cb.tan_half_fov * aspect * cb.right + ndc_y * cb.tan_half_fov * cb.up);
}

fn project_to_pixel(p: vec3<f32>, cb: CamBasis, w: u32, h: u32) -> vec3<f32> {
    let v = p - cb.pos;
    let dist = length(v);
    let zf = dot(v, cb.fwd);
    if (zf <= 0.05) {
        return vec3<f32>(-10.0, -10.0, dist);
    }
    let aspect = f32(w) / f32(h);
    let ndc_x = dot(v, cb.right) / (zf * cb.tan_half_fov * aspect);
    let ndc_y = dot(v, cb.up) / (zf * cb.tan_half_fov);
    let u = (ndc_x * 0.5 + 0.5) * f32(w) - 0.5;
    let vv = (0.5 - ndc_y * 0.5) * f32(h) - 0.5;
    return vec3<f32>(u, vv, dist);
}

fn ped1_center_sim(t_val: f32) -> vec2<f32> {
    return vec2<f32>(-1.55 + 0.21 * t_val, -0.25);
}

fn ped2_center_sim(t_val: f32) -> vec2<f32> {
    // Second independent pedestrian crossing in the OPPOSITE direction!
    return vec2<f32>(0.80 - 0.18 * t_val, -1.60);
}

// Physically modeled all-weather robotics corridor (v2.0):
//  - Dry floor (oid 1) + wet specular asphalt puddle (oid 8 -> 4.8m multi-path pit!)
//  - Frameless infinite tilted glass partition wall (oid 11 when pass_flags & 2u -> ZERO visible frame!)
//    OR Framed glass partition door (oid 9 when (pass_flags & 2u) == 0u)
//  - Curved chrome safety bollard (oid 10)
//  - Thin 9 cm steel safety pole (oid 6)
//  - TWO independent crossing pedestrians (oid 7 moving right, oid 12 moving left -> multi-object wakes!)
fn intersect_robotics_world(ro: vec3<f32>, rd: vec3<f32>, t_val: f32, ignore_glass: bool, pass_flags: u32) -> HitInfo {
    var h: HitInfo;
    h.t = 30.0;
    h.oid = 0u;
    h.normal = vec3<f32>(0.0, 0.0, 1.0);
    h.is_spec = false;

    // Floor y = 0.0 (wet puddle x in [-1.15, 0.25], z in [-1.80, 0.85])
    if (abs(rd.y) > 1e-6) {
        let tt = (0.0 - ro.y) / rd.y;
        if (tt > 0.05 && tt < h.t) {
            let hx = ro.x + tt * rd.x;
            let hz = ro.z + tt * rd.z;
            if (hx >= -3.2 && hx <= 3.2 && hz >= -8.0 && hz <= 5.5) {
                h.t = tt;
                h.normal = vec3<f32>(0.0, 1.0, 0.0);
                if (hx >= -1.15 && hx <= 0.25 && hz >= -1.80 && hz <= 0.85) {
                    h.oid = 8u;
                    h.is_spec = true;
                } else {
                    h.oid = 1u;
                    h.is_spec = false;
                }
            }
        }
    }

    // Ceiling y = 3.2
    if (abs(rd.y) > 1e-6) {
        let tt = (3.2 - ro.y) / rd.y;
        if (tt > 0.05 && tt < h.t) {
            let hx = ro.x + tt * rd.x;
            let hz = ro.z + tt * rd.z;
            if (hx >= -3.2 && hx <= 3.2 && hz >= -8.0 && hz <= 5.5) {
                h.t = tt;
                h.oid = 5u;
                h.normal = vec3<f32>(0.0, -1.0, 0.0);
                h.is_spec = false;
            }
        }
    }

    // Left concrete wall x = -3.2
    if (abs(rd.x) > 1e-6) {
        let tt = (-3.2 - ro.x) / rd.x;
        if (tt > 0.05 && tt < h.t) {
            let hy = ro.y + tt * rd.y;
            let hz = ro.z + tt * rd.z;
            if (hy >= 0.0 && hy <= 3.2 && hz >= -8.0 && hz <= 5.5) {
                h.t = tt;
                h.oid = 2u;
                h.normal = vec3<f32>(1.0, 0.0, 0.0);
                h.is_spec = false;
            }
        }
    }

    // Right wall x = 3.2
    if (abs(rd.x) > 1e-6) {
        let tt = (3.2 - ro.x) / rd.x;
        if (tt > 0.05 && tt < h.t) {
            let hy = ro.y + tt * rd.y;
            let hz = ro.z + tt * rd.z;
            if (hy >= 0.0 && hy <= 3.2 && hz >= -8.0 && hz <= 5.5) {
                h.t = tt;
                h.oid = 3u;
                h.normal = vec3<f32>(-1.0, 0.0, 0.0);
                h.is_spec = false;
            }
        }
    }

    // Far back wall z = -8.0
    if (abs(rd.z) > 1e-6) {
        let tt = (-8.0 - ro.z) / rd.z;
        if (tt > 0.05 && tt < h.t) {
            let hx = ro.x + tt * rd.x;
            let hy = ro.y + tt * rd.y;
            if (hx >= -3.2 && hx <= 3.2 && hy >= 0.0 && hy <= 3.2) {
                h.t = tt;
                h.oid = 4u;
                h.normal = vec3<f32>(0.0, 0.0, 1.0);
                h.is_spec = false;
            }
        }
    }

    // Glass partition: either FRAMELESS INFINITE TILTED GLASS WALL (bit 1) OR Framed Glass Door!
    if (!ignore_glass) {
        if ((pass_flags & 2u) != 0u) {
            // Tilted frameless glass wall: -0.14*x + z = -3.35 -> extends edge-to-edge on right (x in [0.65, 3.2], y in [0.0, 3.2], NO FRAME!)
            let gn = normalize(vec3<f32>(-0.14, 0.0, 1.0));
            let gd = -3.35 / length(vec3<f32>(-0.14, 0.0, 1.0));
            let denom = dot(rd, gn);
            if (abs(denom) > 1e-6) {
                let tt = (gd - dot(ro, gn)) / denom;
                if (tt > 0.05 && tt < h.t) {
                    let hx = ro.x + tt * rd.x;
                    let hy = ro.y + tt * rd.y;
                    if (hx >= 0.65 && hx <= 3.20 && hy >= 0.0 && hy <= 3.20) {
                        h.t = tt;
                        h.oid = 11u;
                        h.normal = gn;
                        h.is_spec = true;
                    }
                }
            }
        } else if (abs(rd.z) > 1e-6) {
            let tt = (-3.6 - ro.z) / rd.z;
            if (tt > 0.05 && tt < h.t) {
                let hx = ro.x + tt * rd.x;
                let hy = ro.y + tt * rd.y;
                if (hx >= 0.25 && hx <= 2.45 && hy >= 0.0 && hy <= 2.55) {
                    h.t = tt;
                    h.normal = vec3<f32>(0.0, 0.0, 1.0);
                    if (hx >= 0.55 && hx <= 2.15 && hy >= 0.15 && hy <= 2.28) {
                        h.oid = 9u;
                        h.is_spec = true;
                    } else {
                        h.oid = 4u;
                        h.is_spec = false;
                    }
                }
            }
        }
    }

    let a = rd.x * rd.x + rd.z * rd.z;
    if (a > 1e-8) {
        // Thin 9 cm steel safety pole at (-1.05, -1.65), r = 0.045
        {
            let ocx = ro.x - (-1.05);
            let ocz = ro.z - (-1.65);
            let b = 2.0 * (ocx * rd.x + ocz * rd.z);
            let c = ocx * ocx + ocz * ocz - 0.045 * 0.045;
            let disc = b * b - 4.0 * a * c;
            if (disc >= 0.0) {
                let tt = (-b - sqrt(disc)) / (2.0 * a);
                if (tt > 0.05 && tt < h.t) {
                    let hy = ro.y + tt * rd.y;
                    if (hy >= 0.0 && hy <= 1.92) {
                        h.t = tt;
                        h.oid = 6u;
                        let hx = ro.x + tt * rd.x;
                        let hz = ro.z + tt * rd.z;
                        h.normal = normalize(vec3<f32>(hx + 1.05, 0.0, hz + 1.65));
                        h.is_spec = false;
                    }
                }
            }
        }
        // Curved chrome safety bollard at (1.55, -1.10), r = 0.20
        {
            let ocx = ro.x - 1.55;
            let ocz = ro.z - (-1.10);
            let b = 2.0 * (ocx * rd.x + ocz * rd.z);
            let c = ocx * ocx + ocz * ocz - 0.20 * 0.20;
            let disc = b * b - 4.0 * a * c;
            if (disc >= 0.0) {
                let tt = (-b - sqrt(disc)) / (2.0 * a);
                if (tt > 0.05 && tt < h.t) {
                    let hy = ro.y + tt * rd.y;
                    if (hy >= 0.0 && hy <= 1.25) {
                        h.t = tt;
                        h.oid = 10u;
                        let hx = ro.x + tt * rd.x;
                        let hz = ro.z + tt * rd.z;
                        h.normal = normalize(vec3<f32>(hx - 1.55, 0.0, hz + 1.10));
                        h.is_spec = true;
                    }
                }
            }
        }
        // Pedestrian #1 moving RIGHT (r = 0.26m, h = 1.75m)
        {
            let pc = ped1_center_sim(t_val);
            let ocx = ro.x - pc.x;
            let ocz = ro.z - pc.y;
            let b = 2.0 * (ocx * rd.x + ocz * rd.z);
            let c = ocx * ocx + ocz * ocz - 0.26 * 0.26;
            let disc = b * b - 4.0 * a * c;
            if (disc >= 0.0) {
                let tt = (-b - sqrt(disc)) / (2.0 * a);
                if (tt > 0.05 && tt < h.t) {
                    let hy = ro.y + tt * rd.y;
                    if (hy >= 0.0 && hy <= 1.75) {
                        h.t = tt;
                        h.oid = 7u;
                        let hx = ro.x + tt * rd.x;
                        let hz = ro.z + tt * rd.z;
                        h.normal = normalize(vec3<f32>(hx - pc.x, 0.0, hz - pc.y));
                        h.is_spec = false;
                    }
                }
            }
        }
        // Pedestrian #2 moving LEFT in the opposite direction (r = 0.24m, h = 1.70m)!
        {
            let pc = ped2_center_sim(t_val);
            let ocx = ro.x - pc.x;
            let ocz = ro.z - pc.y;
            let b = 2.0 * (ocx * rd.x + ocz * rd.z);
            let c = ocx * ocx + ocz * ocz - 0.24 * 0.24;
            let disc = b * b - 4.0 * a * c;
            if (disc >= 0.0) {
                let tt = (-b - sqrt(disc)) / (2.0 * a);
                if (tt > 0.05 && tt < h.t) {
                    let hy = ro.y + tt * rd.y;
                    if (hy >= 0.0 && hy <= 1.70) {
                        h.t = tt;
                        h.oid = 12u;
                        let hx = ro.x + tt * rd.x;
                        let hz = ro.z + tt * rd.z;
                        h.normal = normalize(vec3<f32>(hx - pc.x, 0.0, hz - pc.y));
                        h.is_spec = false;
                    }
                }
            }
        }
    }
    return h;
}

fn world_hash_idx(p: vec3<f32>, n: vec3<f32>) -> u32 {
    let ix = bitcast<u32>(i32(floor(p.x / HASH_CELL)));
    let iy = bitcast<u32>(i32(floor(p.y / HASH_CELL)));
    let iz = bitcast<u32>(i32(floor(p.z / HASH_CELL)));
    let an = abs(n);
    var nf: u32 = 4u;
    if (an.x >= an.y && an.x >= an.z) {
        nf = select(1u, 0u, n.x >= 0.0);
    } else if (an.y >= an.x && an.y >= an.z) {
        nf = select(3u, 2u, n.y >= 0.0);
    } else {
        nf = select(5u, 4u, n.z >= 0.0);
    }
    return ((ix * 73856093u) ^ (iy * 19349663u) ^ (iz * 83492791u) ^ (nf * 2654435761u)) & HASH_MASK;
}

// Pack (depth_m [0..30m] in top 16 bits, flags+hl in bottom 16 bits) for lock-free atomicMin z-buffering!
fn pack_pred_z(z: f32, hl: f32, was_ghost: u32, is_innov: u32) -> u32 {
    let zq = u32(clamp(z * 1024.0, 0.0, 65535.0));
    let hq = u32(clamp(hl, 0.0, 63.0));
    return (zq << 16u) | (hq << 2u) | ((was_ghost & 1u) << 1u) | (is_innov & 1u);
}

fn unpack_pred_z(v: u32) -> vec4<f32> {
    if (v == 0xFFFFFFFFu) {
        return vec4<f32>(30.0, 0.0, 0.0, 0.0);
    }
    let z = f32(v >> 16u) * (1.0 / 1024.0);
    let hl = f32((v >> 2u) & 63u);
    let wg = f32((v >> 1u) & 1u);
    let id = f32(v & 1u);
    return vec4<f32>(z, hl, wg, id);
}
