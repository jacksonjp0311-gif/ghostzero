// ============================================================================
// Pass 0: Pre-Scan SE(3) + Blind Dynamic-Wake Splat & Strict <= 1.000 Active
//         Solid-State LiDAR Beam Steering Allocator (4 storage bufs per pass!)
// ============================================================================

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> prev_depth_meta: array<vec4<f32>>;  // (z, hl, was_ghost, was_dyn)
@group(0) @binding(2) var<storage, read_write> pred_z_u32: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> old_dyn_mask: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> scene_state: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> pulses_pred: array<vec4<f32>>; // (pulses, pred_z, pred_hl, pred_flags)

// Entry 0a: Reset per-frame atomic buffers (pred_z=0xFFFFFFFF, old_dyn=0, stats/hist=0)
@compute @workgroup_size(8, 8, 1)
fn main_clear(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x == 0u && gid.y == 0u) {
        // Clear pulse counters [0..3], current dyn accum [4..6], dyn max_y [13], and 32-bin floor hist [16..47]
        for (var k: u32 = 0u; k < 7u; k = k + 1u) {
            atomicStore(&scene_state[k], 0u);
        }
        atomicStore(&scene_state[13], 0u);
        for (var b: u32 = 16u; b < 48u; b = b + 1u) {
            atomicStore(&scene_state[b], 0u);
        }
    }
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let idx = gid.y * u.width + gid.x;
    atomicStore(&pred_z_u32[idx], 0xFFFFFFFFu);
    atomicStore(&old_dyn_mask[idx], 0u);
}

// Entry 0b: Crack-closed SE(3) + Blind-Velocity Forward Splat & 2px Dilated Wake Mark!
@compute @workgroup_size(8, 8, 1)
fn main_splat(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height || u.frame_idx == 0u) {
        return;
    }
    let idx = gid.y * u.width + gid.x;
    let pm = prev_depth_meta[idx];
    let zp = pm.x;
    if (zp <= 0.10 || zp >= 28.0) {
        return;
    }

    let cb_prev = get_rover_camera(u.time_val - u.dt_step, u.cam_yaw, u.cam_pitch, u.cam_dist);
    let cb_curr = get_rover_camera(u.time_val, u.cam_yaw, u.cam_pitch, u.cam_dist);
    let rd_p = ray_dir_for_pixel(gid.x, gid.y, u.width, u.height, cb_prev);
    var p0 = cb_prev.pos + zp * rd_p;

    let is_dyn = pm.w > 0.5;
    let was_ghost = select(0u, 1u, pm.z > 0.5);

    if (is_dyn) {
        // Mark OLD dynamic silhouette dilated by 2px -> exact disocclusion wake safety zone!
        let old_p = project_to_pixel(p0, cb_curr, u.width, u.height);
        let ox0 = i32(round(old_p.x));
        let oy0 = i32(round(old_p.y));
        let d_rad = max(4, i32(u.width / 160u));
        for (var dy: i32 = -d_rad; dy <= d_rad; dy = dy + 1) {
            let yy = oy0 + dy;
            if (yy < 0 || yy >= i32(u.height)) { continue; }
            for (var dx: i32 = -d_rad; dx <= d_rad; dx = dx + 1) {
                let xx = ox0 + dx;
                if (xx >= 0 && xx < i32(u.width)) {
                    atomicStore(&old_dyn_mask[u32(yy) * u.width + u32(xx)], 1u);
                }
            }
        }
        // Advance predicted moving object by blindly estimated SE(3) velocity (est_dvx, est_dvz)
        let dvx = f32(atomicLoad(&scene_state[10])) / DYN_SCALE - DYN_BIAS;
        let dvz = f32(atomicLoad(&scene_state[11])) / DYN_SCALE - DYN_BIAS;
        p0.x = p0.x + clamp(dvx, -0.7, 0.7);
        p0.z = p0.z + clamp(dvz, -0.7, 0.7);
    }

    let proj = project_to_pixel(p0, cb_curr, u.width, u.height);
    let ixc = i32(round(proj.x));
    let iyc = i32(round(proj.y));
    let packed = pack_pred_z(proj.z, pm.y, was_ghost, select(0u, 1u, is_dyn));
    // Close subpixel cracks on near dynamic body cleanly; keep static splat tight at rad=1 (zero smear!)
    let rad: i32 = select(select(1, 0, pm.y < 1.5), 2, is_dyn);

    for (var oy: i32 = -rad; oy <= rad; oy = oy + 1) {
        let yy = iyc + oy;
        if (yy < 0 || yy >= i32(u.height)) { continue; }
        for (var ox: i32 = -rad; ox <= rad; ox = ox + 1) {
            let xx = ixc + ox;
            if (xx >= 0 && xx < i32(u.width)) {
                atomicMin(&pred_z_u32[u32(yy) * u.width + u32(xx)], packed);
            }
        }
    }
}

var<workgroup> wg_pulses: atomic<u32>;
var<workgroup> wg_disocc: atomic<u32>;
var<workgroup> wg_edge: atomic<u32>;
var<workgroup> wg_calm: atomic<u32>;

// Entry 0c: Closed-Loop Active Solid-State Beam Allocator + Workgroup-Reduced Hardware Atomic Counter!
@compute @workgroup_size(8, 8, 1)
fn main_budget(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
) {
    if (lidx == 0u) {
        atomicStore(&wg_pulses, 0u);
        atomicStore(&wg_disocc, 0u);
        atomicStore(&wg_edge, 0u);
        atomicStore(&wg_calm, 0u);
    }
    workgroupBarrier();

    var npul: u32 = 0u;
    var c_dis: u32 = 0u;
    var c_edg: u32 = 0u;
    var c_clm: u32 = 0u;

    if (gid.x < u.width && gid.y < u.height) {
        let idx = gid.y * u.width + gid.x;
        let pr = unpack_pred_z(atomicLoad(&pred_z_u32[idx]));
        let pred_z = pr.x;
        let pred_hl = pr.y;
        let pred_ghost = pr.z > 0.5;
        let pred_dyn = pr.w > 0.5;
        let was_old_dyn = atomicLoad(&old_dyn_mask[idx]) != 0u;

        npul = 1u;
        if (u.mode == 4u && u.frame_idx >= 3u) {
            let margin_x = max(3u, u.width / 48u);
            let margin_y = max(2u, u.height / 40u);
            let in_int = (gid.x >= margin_x && gid.x + margin_x < u.width && gid.y >= margin_y && gid.y + margin_y < u.height);
            let is_wake = (was_old_dyn && !pred_dyn);

            // Blind 3D dynamic safety envelope: NEVER skip a laser pulse near a moving obstacle!
            let dyn_cnt = atomicLoad(&scene_state[9]);
            var near_dyn_zone = false;
            if (dyn_cnt >= 4u && pred_z < 25.0) {
                let cb_c = get_rover_camera(u.time_val, u.cam_yaw, u.cam_pitch, u.cam_dist);
                let wp_p = cb_c.pos + pred_z * ray_dir_for_pixel(gid.x, gid.y, u.width, u.height, cb_c);
                let dcx = f32(atomicLoad(&scene_state[7])) / DYN_SCALE - DYN_BIAS;
                let dcz = f32(atomicLoad(&scene_state[8])) / DYN_SCALE - DYN_BIAS;
                let dcy = f32(atomicLoad(&scene_state[14])) / DYN_SCALE - DYN_BIAS;
                let dx_ = wp_p.x - dcx;
                let dz_ = wp_p.z - dcz;
                if (dx_ * dx_ + dz_ * dz_ < 0.95 * 0.95 && abs(wp_p.y - dcy) < 1.45) {
                    near_dyn_zone = true;
                }
            }

            if (in_int && is_wake) {
                // Freshly uncovered moving-object disocclusion safety wake -> fire 4x dense laser pulses!
                npul = 4u;
                c_dis = 1u;
            } else if (in_int && pred_z > 25.0) {
                // Newly exposed static parallax disocclusion crack -> fire 2x laser pulses!
                npul = 2u;
                c_edg = 1u;
            } else {
                var edge = false;
                let st = max(1u, u.width / 320u);
                if (gid.y >= st && gid.y + st < u.height) {
                    let zu = unpack_pred_z(atomicLoad(&pred_z_u32[(gid.y - st) * u.width + gid.x])).x;
                    let zd = unpack_pred_z(atomicLoad(&pred_z_u32[(gid.y + st) * u.width + gid.x])).x;
                    if (abs(zu - pred_z) > 0.50 || abs(zd - pred_z) > 0.50) { edge = true; }
                }
                if (gid.x >= st && gid.x + st < u.width) {
                    let zl = unpack_pred_z(atomicLoad(&pred_z_u32[gid.y * u.width + (gid.x - st)])).x;
                    let zr = unpack_pred_z(atomicLoad(&pred_z_u32[gid.y * u.width + (gid.x + st)])).x;
                    if (abs(zl - pred_z) > 0.50 || abs(zr - pred_z) > 0.50) { edge = true; }
                }
                if (edge && in_int) {
                    // Thin safety poles & obstacle silhouettes -> 2x pulses!
                    npul = 2u;
                    c_edg = 1u;
                } else if (!pred_ghost && !pred_dyn && !was_old_dyn && !near_dyn_zone && pred_hl >= 2.0 && pred_z > 1.5 && pred_z < 20.0) {
                    // Converged static non-ghost wall/floor far from moving bodies -> crisp 1x1 blue-noise skip!
                    c_clm = 1u;
                    let bn = fract(ign_blue(gid.x, gid.y, f32(u.frame_idx & 63u)) + 0.6180339 * f32(u.frame_idx));
                    if (bn < u.p_skip) {
                        npul = 0u;
                    }
                }
            }
        }

        let pflags = select(0.0, 1.0, pred_ghost) + select(0.0, 2.0, pred_dyn) + select(0.0, 4.0, was_old_dyn);
        pulses_pred[idx] = vec4<f32>(f32(npul), pred_z, pred_hl, pflags);
    }

    if (npul > 0u) { atomicAdd(&wg_pulses, npul); }
    if (c_dis > 0u) { atomicAdd(&wg_disocc, 1u); }
    if (c_edg > 0u) { atomicAdd(&wg_edge, 1u); }
    if (c_clm > 0u) { atomicAdd(&wg_calm, 1u); }
    workgroupBarrier();

    if (lidx == 0u) {
        let p = atomicLoad(&wg_pulses);
        let d = atomicLoad(&wg_disocc);
        let e = atomicLoad(&wg_edge);
        let c = atomicLoad(&wg_calm);
        if (p > 0u) { atomicAdd(&scene_state[0], p); }
        if (d > 0u) { atomicAdd(&scene_state[1], d); }
        if (e > 0u) { atomicAdd(&scene_state[2], e); }
        if (c > 0u) { atomicAdd(&scene_state[3], c); }
    }
}
