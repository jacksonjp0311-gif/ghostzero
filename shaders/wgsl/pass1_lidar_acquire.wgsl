// ============================================================================
// Pass 1: Physical Multi-Pulse Solid-State LiDAR / ToF Sensor Acquisition
//   + Exact 3D Ground Truth (isolated into gt_buf, NEVER bound to Pass 2-4!)
//   + On-GPU Blind IMU Floor Histogram & Blind SE(3) Dynamic Cluster Tracker!
// Strictly 4 storage buffers!
// ============================================================================

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> pulses_pred: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> raw_sensor: array<vec4<f32>>; // (raw_z, raw_int, raw_echo1, has_dual_f32)
@group(0) @binding(3) var<storage, read_write> gt_buf: array<vec4<f32>>;     // (gt_z, gt_oid, gt_is_ghost, gt_nx)
@group(0) @binding(4) var<storage, read_write> scene_state: array<atomic<u32>>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let idx = gid.y * u.width + gid.x;
    let cb = get_rover_camera(u.time_val, u.cam_yaw, u.cam_pitch, u.cam_dist);
    let rd = ray_dir_for_pixel(gid.x, gid.y, u.width, u.height, cb);

    let hit = intersect_robotics_world(cb.pos, rd, u.time_val, false);
    gt_buf[idx] = vec4<f32>(hit.t, f32(hit.oid), select(0.0, 1.0, hit.is_spec), hit.normal.x);

    let pp = pulses_pred[idx];
    let npul = u32(round(pp.x));
    let pred_z = pp.y;

    if (npul == 0u) {
        // 0-pulse calm skipped pixel: emit sentinel -1.0 -> carries SE(3) prediction cleanly!
        raw_sensor[idx] = vec4<f32>(-1.0, 0.0, 0.0, 0.0);
        return;
    }

    var seed: u32 = pcg_u32(gid.x * 1973u + gid.y * 9277u + (u.frame_idx + 1u) * 26699u + 137u);
    let cos_inc = max(0.08, abs(dot(-rd, hit.normal)));
    let sig = 0.014 + 0.0045 * hit.t * hit.t / max(0.18, cos_inc);

    var meas_t: f32 = hit.t;
    var inten: f32 = 0.0;
    var echo1: f32 = 0.0;
    var has_dual: f32 = 0.0;

    if (hit.is_spec) {
        // Multi-path specular ghost physics (wet asphalt puddle oid 8, glass door oid 9, chrome bollard oid 10)
        let hp = cb.pos + hit.t * rd;
        let u_spec = rand_f32(&seed);
        let g1 = rand_gauss(&seed);
        let g2 = rand_gauss(&seed);
        if (hit.oid == 9u) {
            let h2 = intersect_robotics_world(hp + rd * 0.02, rd, u.time_val, true);
            if (u_spec < 0.85) {
                meas_t = hit.t + h2.t + g2 * 0.06;
                inten = (0.09 * max(0.25, cos_inc)) / max(0.5, meas_t * meas_t);
                if (u_spec < 0.30) {
                    echo1 = hit.t + g1 * 0.03;
                    has_dual = 1.0;
                }
            } else {
                meas_t = max(0.15, hit.t + g1 * sig);
                inten = (0.65 * max(0.25, cos_inc)) / max(0.5, meas_t * meas_t);
            }
        } else {
            let rdir = reflect(rd, hit.normal);
            let h2 = intersect_robotics_world(hp + hit.normal * 0.01, rdir, u.time_val, false);
            if (u_spec < 0.88) {
                meas_t = hit.t + h2.t + g2 * 0.08;
                inten = (0.08 * max(0.25, cos_inc)) / max(0.5, meas_t * meas_t);
            } else {
                meas_t = max(0.15, hit.t + g1 * sig);
                inten = (0.65 * max(0.25, cos_inc)) / max(0.5, meas_t * meas_t);
            }
        }
    } else {
        // Non-specular diffuse/obstacle target: average npul real independent pulses!
        var acc: f32 = 0.0;
        for (var k: u32 = 0u; k < npul; k = k + 1u) {
            let g_ = rand_gauss(&seed);
            acc = acc + max(0.15, hit.t + g_ * sig);
        }
        meas_t = acc / f32(npul);
        let rho = 0.65 + 0.10 * clamp(rand_gauss(&seed), -1.0, 1.0);
        inten = (rho * max(0.25, cos_inc)) / max(0.5, meas_t * meas_t);

        // Realistic beam-divergence FLYING PIXEL on foreground obstacle silhouette edges (1-pulse only; multi-pulse rejects via median!)
        if (npul == 1u && (hit.oid == 6u || hit.oid == 7u) && gid.x > 0u && gid.x + 1u < u.width) {
            let rd_r = ray_dir_for_pixel(gid.x + 1u, gid.y, u.width, u.height, cb);
            let hr = intersect_robotics_world(cb.pos, rd_r, u.time_val, false);
            let rd_l = ray_dir_for_pixel(gid.x - 1u, gid.y, u.width, u.height, cb);
            let hl_ = intersect_robotics_world(cb.pos, rd_l, u.time_val, false);
            var bg_t: f32 = -1.0;
            if (hr.oid != hit.oid && abs(hr.t - hit.t) > 0.8) { bg_t = hr.t; }
            else if (hl_.oid != hit.oid && abs(hl_.t - hit.t) > 0.8) { bg_t = hl_.t; }
            if (bg_t > 0.0 && rand_f32(&seed) < 0.42) {
                meas_t = 0.52 * hit.t + 0.48 * bg_t;
            }
        }
    }

    raw_sensor[idx] = vec4<f32>(meas_t, inten, echo1, has_dual);

    // Subsampled (4x4) on-GPU blind telemetry updates (ZERO oracle, reads ONLY meas_t & inten!):
    if ((gid.x & 3u) == 0u && (gid.y & 3u) == 0u) {
        let wp = cb.pos + meas_t * rd;
        // 1. Blind IMU gravity-aligned ground-height histogram (lower half of frame, high reflectivity)
        if (gid.y >= u.height / 2u && inten * meas_t * meas_t > 0.14) {
            let bi = i32(floor((wp.y + 1.2) / 0.05));
            if (bi >= 0 && bi < 32) {
                atomicAdd(&scene_state[16u + u32(bi)], 1u);
            }
        }
        // 2. Blind SE(3) full-body moving-foreground centroid (X, Y, Z) on non-specular returns ONLY!
        let pred_dyn = (u32(round(pp.w)) & 2u) != 0u;
        let non_spec = (inten * meas_t * meas_t) > 0.16;
        let is_new_fg = (pred_z < 25.0 && meas_t < pred_z - 0.65 && wp.y > 0.15 && wp.y < 2.6);
        let is_tracked_fg = (pred_dyn && abs(meas_t - pred_z) < 0.50 && wp.y > 0.10);
        if (u.frame_idx >= 1u && non_spec && (is_new_fg || is_tracked_fg)) {
            let qx = u32(clamp((wp.x + DYN_BIAS) * DYN_SCALE, 0.0, 65535.0));
            let qz = u32(clamp((wp.z + DYN_BIAS) * DYN_SCALE, 0.0, 65535.0));
            let qy = u32(clamp((wp.y + DYN_BIAS) * DYN_SCALE, 0.0, 65535.0));
            atomicAdd(&scene_state[4], qx);
            atomicAdd(&scene_state[5], qz);
            atomicAdd(&scene_state[6], 1u);
            atomicAdd(&scene_state[13], qy);
        }
    }
}

// Entry 1b: 1-thread GPU finalizer -> computes exact blind y_ground & moving obstacle velocity on GPU!
@compute @workgroup_size(1, 1, 1)
fn main_finalize_state() {
    // 1. Auto-estimated ground plane height y_ground from 32-bin IMU histogram [16..47]
    var best_b: u32 = 24u; // default 0.0m if empty
    var best_c: u32 = 0u;
    for (var b: u32 = 0u; b < 32u; b = b + 1u) {
        let c = atomicLoad(&scene_state[16u + b]);
        if (c > best_c) {
            best_c = c;
            best_b = b;
        }
    }
    let y_g = -1.2 + (f32(best_b) + 0.5) * 0.05;
    atomicStore(&scene_state[12], u32(clamp((y_g + DYN_BIAS) * DYN_SCALE, 0.0, 65535.0)));

    // 2. Blind dynamic obstacle centroid & velocity update
    let cnt = atomicLoad(&scene_state[6]);
    if (cnt >= 4u) {
        let cx_u = atomicLoad(&scene_state[4]) / cnt;
        let cz_u = atomicLoad(&scene_state[5]) / cnt;
        let ncx = f32(cx_u) / DYN_SCALE - DYN_BIAS;
        let ncz = f32(cz_u) / DYN_SCALE - DYN_BIAS;

        let pcnt = atomicLoad(&scene_state[9]);
        if (pcnt >= 4u) {
            let pcx = f32(atomicLoad(&scene_state[7])) / DYN_SCALE - DYN_BIAS;
            let pcz = f32(atomicLoad(&scene_state[8])) / DYN_SCALE - DYN_BIAS;
            let old_vx = f32(atomicLoad(&scene_state[10])) / DYN_SCALE - DYN_BIAS;
            let old_vz = f32(atomicLoad(&scene_state[11])) / DYN_SCALE - DYN_BIAS;
            let nvx = 0.5 * old_vx + 0.5 * clamp(ncx - pcx, -0.6, 0.6);
            let nvz = 0.5 * old_vz + 0.5 * clamp(ncz - pcz, -0.6, 0.6);
            atomicStore(&scene_state[10], u32(clamp((nvx + DYN_BIAS) * DYN_SCALE, 0.0, 65535.0)));
            atomicStore(&scene_state[11], u32(clamp((nvz + DYN_BIAS) * DYN_SCALE, 0.0, 65535.0)));
        } else {
            atomicStore(&scene_state[10], u32(DYN_BIAS * DYN_SCALE));
            atomicStore(&scene_state[11], u32(DYN_BIAS * DYN_SCALE));
        }
        atomicStore(&scene_state[7], cx_u);
        atomicStore(&scene_state[8], cz_u);
        atomicStore(&scene_state[9], cnt);
        let cy_u = atomicLoad(&scene_state[13]) / cnt;
        atomicStore(&scene_state[14], cy_u);
    } else if (u.frame_idx == 0u) {
        atomicStore(&scene_state[7], u32(DYN_BIAS * DYN_SCALE));
        atomicStore(&scene_state[8], u32(DYN_BIAS * DYN_SCALE));
        atomicStore(&scene_state[9], 0u);
        atomicStore(&scene_state[10], u32(DYN_BIAS * DYN_SCALE));
        atomicStore(&scene_state[11], u32(DYN_BIAS * DYN_SCALE));
        atomicStore(&scene_state[14], u32((0.9 + DYN_BIAS) * DYN_SCALE));
    }
}
