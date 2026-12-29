// ============================================================================
// Pass 1 (v2.0): All-Weather Multi-Pulse Solid-State LiDAR + Heavy Rain
//   + Law 6 Active Microsecond Rain-Piercing + Law 7 Sparse 4D Radar Anchor
//   + On-GPU Exact 3x3 Projective 1/z Frameless-Glass Solver!
// Strictly 4 storage buffers! gt_buf NEVER bound to Pass 2-4!
// ============================================================================

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> pulses_pred: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> raw_sensor: array<vec4<f32>>; // (raw_z, raw_int, raw_echo1, has_dual_f32)
@group(0) @binding(3) var<storage, read_write> gt_buf: array<vec4<f32>>;     // (gt_z, gt_oid, gt_is_ghost, gt_is_rain)
@group(0) @binding(4) var<storage, read_write> scene_state: array<atomic<u32>>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let idx = gid.y * u.width + gid.x;
    let cb = get_rover_camera(u.time_val, u.cam_yaw, u.cam_pitch, u.cam_dist);
    let rd = ray_dir_for_pixel(gid.x, gid.y, u.width, u.height, cb);

    let hit = intersect_robotics_world(cb.pos, rd, u.time_val, false, u.pass_flags);
    let pp = pulses_pred[idx];
    let npul = u32(round(pp.x));

    if (npul == 0u) {
        gt_buf[idx] = vec4<f32>(hit.t, f32(hit.oid), select(0.0, 1.0, hit.is_spec), 0.0);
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
        let hp = cb.pos + hit.t * rd;
        let u_spec = rand_f32(&seed);
        let g1 = rand_gauss(&seed);
        let g2 = rand_gauss(&seed);
        if (hit.oid == 9u || hit.oid == 11u) {
            let h2 = intersect_robotics_world(hp + rd * 0.02, rd, u.time_val, true, u.pass_flags);
            if (u_spec < 0.88) {
                meas_t = hit.t + h2.t + g2 * 0.06;
                inten = (0.085 * max(0.25, cos_inc)) / max(0.5, meas_t * meas_t);
                if (hit.oid == 9u && u_spec < 0.28) {
                    echo1 = hit.t + g1 * 0.03;
                    has_dual = 1.0;
                }
            } else {
                meas_t = max(0.15, hit.t + g1 * sig);
                inten = (0.65 * max(0.25, cos_inc)) / max(0.5, meas_t * meas_t);
            }
        } else {
            let rdir = reflect(rd, hit.normal);
            let h2 = intersect_robotics_world(hp + hit.normal * 0.01, rdir, u.time_val, false, u.pass_flags);
            if (u_spec < 0.88) {
                meas_t = hit.t + h2.t + g2 * 0.08;
                inten = (0.08 * max(0.25, cos_inc)) / max(0.5, meas_t * meas_t);
            } else {
                meas_t = max(0.15, hit.t + g1 * sig);
                inten = (0.65 * max(0.25, cos_inc)) / max(0.5, meas_t * meas_t);
            }
        }
    } else {
        var acc: f32 = 0.0;
        for (var k: u32 = 0u; k < npul; k = k + 1u) {
            let g_ = rand_gauss(&seed);
            acc = acc + max(0.15, hit.t + g_ * sig);
        }
        meas_t = acc / f32(npul);
        let rho = 0.65 + 0.10 * clamp(rand_gauss(&seed), -1.0, 1.0);
        inten = (rho * max(0.25, cos_inc)) / max(0.5, meas_t * meas_t);

        // Realistic beam-divergence FLYING PIXEL on foreground obstacle silhouettes (1-pulse only!)
        if (npul == 1u && (hit.oid == 6u || hit.oid == 7u || hit.oid == 12u) && gid.x > 0u && gid.x + 1u < u.width) {
            let rd_r = ray_dir_for_pixel(gid.x + 1u, gid.y, u.width, u.height, cb);
            let hr = intersect_robotics_world(cb.pos, rd_r, u.time_val, false, u.pass_flags);
            let rd_l = ray_dir_for_pixel(gid.x - 1u, gid.y, u.width, u.height, cb);
            let hl_ = intersect_robotics_world(cb.pos, rd_l, u.time_val, false, u.pass_flags);
            var bg_t: f32 = -1.0;
            if (hr.oid != hit.oid && abs(hr.t - hit.t) > 0.8) { bg_t = hr.t; }
            else if (hl_.oid != hit.oid && abs(hl_.t - hit.t) > 0.8) { bg_t = hl_.t; }
            if (bg_t > 0.0 && rand_f32(&seed) < 0.42) {
                meas_t = 0.52 * hit.t + 0.48 * bg_t;
            }
        }
    }

    // Heavy Rain / Fog Atmospheric Volume Backscatter (when pass_flags & 1u != 0u)
    var rain_gt: f32 = 0.0;
    if ((u.pass_flags & 1u) != 0u) {
        let rain_u = rand_f32(&seed);
        let rain_z = 0.85 + 2.25 * rand_f32(&seed);
        let rain_prob: f32 = 0.045;
        let hit_rain = (rain_u < rain_prob) && (rain_z < hit.t - 0.45);
        if (hit_rain) {
            rain_gt = 1.0;
            let orig_t = meas_t;
            let orig_int = inten;
            meas_t = rain_z;
            let r_refl = 0.012 + 0.028 * rand_f32(&seed);
            inten = r_refl / max(0.5, rain_z * rain_z);

            // Law 6 (Active In-Frame Conditional Microsecond Rain-Piercing):
            // Fires +1 immediate 20us verification pulse ONLY on airborne close low-refl droplets (never wet floor!)
            let y_hit = cb.pos.y + meas_t * rd.y;
            let y_g_cur = select(0.0, f32(atomicLoad(&scene_state[12])) / DYN_SCALE - DYN_BIAS, u.frame_idx > 0u);
            if (u.mode == 4u && u.frame_idx >= 4u && meas_t < 3.8 && (inten * meas_t * meas_t) < 0.055 && y_hit > y_g_cur + 0.06) {
                atomicAdd(&scene_state[0], 1u);
                atomicAdd(&scene_state[15], 1u);
                if (rand_f32(&seed) >= rain_prob) {
                    meas_t = orig_t;
                    inten = orig_int;
                }
            }
        }
    }

    gt_buf[idx] = vec4<f32>(hit.t, f32(hit.oid), select(0.0, 1.0, hit.is_spec), rain_gt);
    raw_sensor[idx] = vec4<f32>(meas_t, inten, echo1, has_dual);

    // 1. Subsampled (4x4) Blind IMU Ground-Height Histogram (ZERO oracle!)
    if ((gid.x & 3u) == 0u && (gid.y & 3u) == 0u) {
        let wp = cb.pos + meas_t * rd;
        if (gid.y >= u.height / 2u && inten * meas_t * meas_t > 0.14) {
            let bi = i32(floor((wp.y + 1.2) / 0.05));
            if (bi >= 0 && bi < 32) {
                atomicAdd(&scene_state[16u + u32(bi)], 1u);
            }
        }
    }

    // 2. Law 7: Ultra-Sparse 77 GHz 4D mmWave Radar Anchor Grid (~12x8 = 96 sparse beams/frame = 0.0046% of 1080p!)
    //    77 GHz radar penetrates rain/fog & reflects off frameless glass directly!
    if ((u.pass_flags & 2u) != 0u && (u.mode == 3u || u.mode == 4u)) {
        let gx_step = max(6u, u.width / 12u);
        let gy_step = max(6u, u.height / 8u);
        let ox = gx_step / 2u + ((u.frame_idx * 17u) % max(1u, gx_step / 2u));
        let oy = gy_step / 2u + ((u.frame_idx * 11u) % max(1u, gy_step / 2u));
        if ((gid.x >= ox) && (((gid.x - ox) % gx_step) == 0u) && (gid.y >= oy) && (((gid.y - oy) % gy_step) == 0u)) {
            let z_rad = max(0.3, hit.t + rand_gauss(&seed) * 0.04);
            let nr = inten * meas_t * meas_t;
            let wp_r = cb.pos + meas_t * rd;
            let y_g_prev = select(0.0, f32(atomicLoad(&scene_state[12])) / DYN_SCALE - DYN_BIAS, u.frame_idx > 0u);
            let wp_rad = cb.pos + z_rad * rd;
            let is_non_puddle_spec = (nr < 0.135) && (meas_t > z_rad + 0.55) && (wp_r.y > y_g_prev - 0.12) && (wp_rad.y > y_g_prev + 1.28) && (z_rad > 2.0);
            if (is_non_puddle_spec) {
                let un = f32(gid.x) / f32(u.width);
                let vn = f32(gid.y) / f32(u.height);
                let q = 1.0 / z_rad;
                atomicAdd(&scene_state[48], u32(RAD_SCALE));
                atomicAdd(&scene_state[49], u32(un * RAD_SCALE));
                atomicAdd(&scene_state[50], u32(vn * RAD_SCALE));
                atomicAdd(&scene_state[51], u32(un * un * RAD_SCALE));
                atomicAdd(&scene_state[52], u32(un * vn * RAD_SCALE));
                atomicAdd(&scene_state[53], u32(vn * vn * RAD_SCALE));
                atomicAdd(&scene_state[54], u32(clamp(q * RAD_SCALE, 0.0, 65535.0)));
                atomicAdd(&scene_state[55], u32(clamp(un * q * RAD_SCALE, 0.0, 65535.0)));
                atomicAdd(&scene_state[56], u32(clamp(vn * q * RAD_SCALE, 0.0, 65535.0)));
            }
        }
    }
}

// Entry 1b: 1-thread GPU finalizer -> computes blind y_ground AND solves exact 3x3 sparse 4D radar 1/z glass plane!
@compute @workgroup_size(1, 1, 1)
fn main_finalize_state() {
    // 1. Auto-estimated ground plane height y_ground from 32-bin IMU histogram [16..47]
    var best_b: u32 = 24u;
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

    // 2. Law 7: Solve exact 3x3 normal equations for frameless-glass plane q(u, v) = a0 + a1*u + a2*v!
    let s00 = f32(atomicLoad(&scene_state[48])) / RAD_SCALE;
    if (u.frame_idx == 0u && s00 < 2.5) {
        atomicStore(&scene_state[60], 0u);
    }
    if (s00 >= 2.5) {
        let s01 = f32(atomicLoad(&scene_state[49])) / RAD_SCALE;
        let s02 = f32(atomicLoad(&scene_state[50])) / RAD_SCALE;
        let s11 = f32(atomicLoad(&scene_state[51])) / RAD_SCALE + 0.002;
        let s12 = f32(atomicLoad(&scene_state[52])) / RAD_SCALE;
        let s22 = f32(atomicLoad(&scene_state[53])) / RAD_SCALE + 0.002;
        let b0 = f32(atomicLoad(&scene_state[54])) / RAD_SCALE;
        let b1 = f32(atomicLoad(&scene_state[55])) / RAD_SCALE;
        let b2 = f32(atomicLoad(&scene_state[56])) / RAD_SCALE;

        let det = s00 * (s11 * s22 - s12 * s12)
                - s01 * (s01 * s22 - s12 * s02)
                + s02 * (s01 * s12 - s11 * s02);
        if (abs(det) > 1e-7) {
            let a0 = (b0 * (s11 * s22 - s12 * s12) - s01 * (b1 * s22 - s12 * b2) + s02 * (b1 * s12 - s11 * b2)) / det;
            let a1 = (s00 * (b1 * s22 - s12 * b2) - b0 * (s01 * s22 - s12 * s02) + s02 * (s01 * b2 - b1 * s02)) / det;
            let a2 = (s00 * (s11 * b2 - b1 * s12) - s01 * (s01 * b2 - b1 * s02) + b0 * (s01 * s12 - s11 * s02)) / det;
            // Smooth lightly with previous frame if already locked
            let had = atomicLoad(&scene_state[60]);
            var f0 = a0; var f1 = a1; var f2 = a2;
            if (had != 0u) {
                let p0 = f32(atomicLoad(&scene_state[57])) / RAD_COEF_SCALE - RAD_COEF_BIAS;
                let p1 = f32(atomicLoad(&scene_state[58])) / RAD_COEF_SCALE - RAD_COEF_BIAS;
                let p2 = f32(atomicLoad(&scene_state[59])) / RAD_COEF_SCALE - RAD_COEF_BIAS;
                f0 = 0.30 * p0 + 0.70 * a0;
                f1 = 0.30 * p1 + 0.70 * a1;
                f2 = 0.30 * p2 + 0.70 * a2;
            }
            atomicStore(&scene_state[57], u32(clamp((f0 + RAD_COEF_BIAS) * RAD_COEF_SCALE, 0.0, 65535.0)));
            atomicStore(&scene_state[58], u32(clamp((f1 + RAD_COEF_BIAS) * RAD_COEF_SCALE, 0.0, 65535.0)));
            atomicStore(&scene_state[59], u32(clamp((f2 + RAD_COEF_BIAS) * RAD_COEF_SCALE, 0.0, 65535.0)));
            atomicStore(&scene_state[60], 1u);
        }
    }
}
