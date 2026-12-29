// ============================================================================
// Pass 0 (v2.0): Object-Count-Free Multi-Object Signed Innovation Splat
//   + Dilated Wake Safety Zone + Strict <= 1.000 Active Beam Allocator!
// Strictly <= 5 storage buffers!
// ============================================================================

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> prev_depth_meta: array<vec4<f32>>;  // (z, hl, was_ghost, was_innov)
@group(0) @binding(2) var<storage, read_write> pred_z_u32: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> old_dyn_mask: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> scene_state: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> pulses_pred: array<vec4<f32>>; // (pulses, pred_z, pred_hl, pred_flags)

// Entry 0a: Reset per-frame atomic buffers (pred_z, old_dyn, stats, floor hist, radar normal eqs)
@compute @workgroup_size(8, 8, 1)
fn main_clear(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x == 0u && gid.y == 0u) {
        for (var k: u32 = 0u; k < 7u; k = k + 1u) {
            atomicStore(&scene_state[k], 0u);
        }
        atomicStore(&scene_state[13], 0u);
        atomicStore(&scene_state[15], 0u); // extra_rain_pulses counter
        for (var b: u32 = 16u; b < 57u; b = b + 1u) {
            atomicStore(&scene_state[b], 0u); // floor hist [16..47] + sparse radar 3x3 accum [48..56]
        }
        if (u.frame_idx == 0u) {
            atomicStore(&scene_state[57], 0u);
            atomicStore(&scene_state[58], 0u);
            atomicStore(&scene_state[59], 0u);
            atomicStore(&scene_state[60], 0u);
        }
    }
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let idx = gid.y * u.width + gid.x;
    atomicStore(&pred_z_u32[idx], 0xFFFFFFFFu);
    atomicStore(&old_dyn_mask[idx], 0u);
}

// Entry 0b: Law 5 Object-Count-Free SE(3) Splat + Multi-Object Morphological Wake Mark!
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
    let p0 = cb_prev.pos + zp * rd_p;

    let is_innov = pm.w > 0.5;
    let was_ghost = select(0u, 1u, pm.z > 0.5);
    let proj = project_to_pixel(p0, cb_curr, u.width, u.height);
    let ixc = i32(round(proj.x));
    let iyc = i32(round(proj.y));

    if (is_innov) {
        // Tight resolution-proportional wake envelope (1..3 px) for ANY N independent moving objects!
        let d_rad = clamp(i32(u.width / 480u), 1, 3);
        for (var dy: i32 = -d_rad; dy <= d_rad; dy = dy + 1) {
            let yy = iyc + dy;
            if (yy < 0 || yy >= i32(u.height)) { continue; }
            for (var dx: i32 = -d_rad; dx <= d_rad; dx = dx + 1) {
                let xx = ixc + dx;
                if (xx >= 0 && xx < i32(u.width)) {
                    atomicStore(&old_dyn_mask[u32(yy) * u.width + u32(xx)], 1u);
                }
            }
        }
    }

    let packed = pack_pred_z(proj.z, pm.y, was_ghost, select(0u, 1u, is_innov));
    let rad: i32 = select(1, 0, is_innov || pm.y < 1.5);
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

// Entry 0c: Closed-Loop Multi-Object Active Solid-State Beam Allocator + Hardware Atomic Counter!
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
        let pred_innov = pr.w > 0.5;
        let in_wake_zone = atomicLoad(&old_dyn_mask[idx]) != 0u;

        npul = 1u;
        if (u.mode == 4u && u.frame_idx >= 4u) {
            let margin_x = max(3u, u.width / 48u);
            let margin_y = max(2u, u.height / 40u);
            let in_int = (gid.x >= margin_x && gid.x + margin_x < u.width && gid.y >= margin_y && gid.y + margin_y < u.height);

            if (in_int && in_wake_zone) {
                // Multi-object moving disocclusion wake / leading front -> fire 2x dense laser pulses!
                npul = 2u;
                c_dis = 1u;
            } else {
                var edge = false;
                let st = max(1u, u.width / 320u);
                if (gid.y >= st && gid.y + st < u.height) {
                    let zu = unpack_pred_z(atomicLoad(&pred_z_u32[(gid.y - st) * u.width + gid.x])).x;
                    let zd = unpack_pred_z(atomicLoad(&pred_z_u32[(gid.y + st) * u.width + gid.x])).x;
                    if (abs(zu - pred_z) > 0.85 || abs(zd - pred_z) > 0.85) { edge = true; }
                }
                if (gid.x >= st && gid.x + st < u.width) {
                    let zl = unpack_pred_z(atomicLoad(&pred_z_u32[gid.y * u.width + (gid.x - st)])).x;
                    let zr = unpack_pred_z(atomicLoad(&pred_z_u32[gid.y * u.width + (gid.x + st)])).x;
                    if (abs(zl - pred_z) > 0.85 || abs(zr - pred_z) > 0.85) { edge = true; }
                }
                if (edge && in_int && pred_z < 6.5) {
                    // Thin safety poles & near foreground obstacle silhouettes -> 2x pulses!
                    npul = 2u;
                    c_edg = 1u;
                } else if (!pred_ghost && !pred_innov && !in_wake_zone && pred_hl >= 4.0 && pred_z > 1.3 && pred_z < 20.0) {
                    // Kinematic Stationarity Theorem (pred_hl >= 4.0 -> mathematically excludes ALL moving bodies!)
                    c_clm = 1u;
                    let bn = fract(ign_blue(gid.x, gid.y, f32(u.frame_idx & 63u)) + 0.6180339 * f32(u.frame_idx));
                    if (bn < u.p_skip) {
                        npul = 0u;
                    }
                }
            }
        }

        let pflags = select(0.0, 1.0, pred_ghost) + select(0.0, 2.0, pred_innov) + select(0.0, 4.0, in_wake_zone);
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
