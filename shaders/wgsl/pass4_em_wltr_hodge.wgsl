// ============================================================================
// Pass 4: Exact Metric Projective Inverse-Depth Local Tangent Regression
//   (EM-WLTR in q = 1/z = a + b*dx + c*dy) + Fair Baseline Modes (Raw / JB / SE3)!
// Strictly 4 storage buffers! gt_buf NEVER bound!
// ============================================================================

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> temp_filt_buf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> raw_sensor: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> prev_depth_meta: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> curr_depth_meta: array<vec4<f32>>;

fn solve_3x3_a0(a00: f32, a01: f32, a02: f32, a11: f32, a12: f32, a22: f32, b0: f32, b1: f32, b2: f32) -> vec2<f32> {
    let det = a00 * (a11 * a22 - a12 * a12) - a01 * (a01 * a22 - a12 * a02) + a02 * (a01 * a12 - a11 * a02);
    if (abs(det) < 1e-8) {
        return vec2<f32>(b0 / max(1e-8, a00), 0.0);
    }
    let num0 = b0 * (a11 * a22 - a12 * a12) - a01 * (b1 * a22 - a12 * b2) + a02 * (b1 * a12 - a11 * b2);
    return vec2<f32>(num0 / det, 1.0);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let idx = gid.y * u.width + gid.x;
    let st = i32(max(1u, u.width / 640u));

    // Mode 0: Raw 1-Pulse Solid-State LiDAR / ToF (passthrough)
    if (u.mode == 0u) {
        let r0 = raw_sensor[idx].x;
        let rz = max(0.15, select(prev_depth_meta[idx].x, r0, r0 > 0.0));
        curr_depth_meta[idx] = vec4<f32>(rz, 1.0, 0.0, 0.0);
        return;
    }

    // Mode 1: Classic Joint-Bilateral Depth SDK (5x5 spatial + Gaussian depth range weight)
    if (u.mode == 1u) {
        let r0 = raw_sensor[idx].x;
        let zc = max(0.15, select(prev_depth_meta[idx].x, r0, r0 > 0.0));
        var sw: f32 = 0.0;
        var sz: f32 = 0.0;
        for (var dy: i32 = -2; dy <= 2; dy = dy + 1) {
            let yy = u32(clamp(i32(gid.y) + dy * st, 0, i32(u.height) - 1));
            for (var dx: i32 = -2; dx <= 2; dx = dx + 1) {
                let xx = u32(clamp(i32(gid.x) + dx * st, 0, i32(u.width) - 1));
                let r_n = raw_sensor[yy * u.width + xx].x;
                if (r_n <= 0.0) { continue; }
                let zn = max(0.15, r_n);
                let dz = zn - zc;
                let w = exp(-f32(dx * dx + dy * dy) * (1.0 / 4.5) - (dz * dz) * (1.0 / (0.18 * 0.18)));
                sz = sz + w * zn;
                sw = sw + w;
            }
        }
        curr_depth_meta[idx] = vec4<f32>(select(zc, sz / max(1e-8, sw), sw > 1e-6), 1.0, 0.0, 0.0);
        return;
    }

    // Mode 2: Classic Temporal SE(3) Ego-Warp EMA
    if (u.mode == 2u) {
        let zc = max(0.15, raw_sensor[idx].x);
        var out_z = zc;
        if (u.frame_idx > 0u) {
            let cb_c = get_rover_camera(u.time_val, u.cam_yaw, u.cam_pitch, u.cam_dist);
            let cb_p = get_rover_camera(u.time_val - u.dt_step, u.cam_yaw, u.cam_pitch, u.cam_dist);
            let wp = cb_c.pos + zc * ray_dir_for_pixel(gid.x, gid.y, u.width, u.height, cb_c);
            let proj = project_to_pixel(wp, cb_p, u.width, u.height);
            let ix = i32(round(proj.x));
            let iy = i32(round(proj.y));
            if (ix >= 0 && ix < i32(u.width) && iy >= 0 && iy < i32(u.height)) {
                let zp = prev_depth_meta[u32(iy) * u.width + u32(ix)].x;
                if (abs(zp - proj.z) < 0.25) {
                    out_z = 0.72 * (zc + (zp - proj.z)) + 0.28 * zc;
                }
            }
        }
        curr_depth_meta[idx] = vec4<f32>(out_z, 1.0, 0.0, 0.0);
        return;
    }

    // Modes 3 & 4: GhostZero Law 3 -> Edge-Masked Weighted Local Tangent Regression (EM-WLTR) in q = 1/z!
    // Every 3D plane (tilted grazing road, ramp, wall, glass door) is EXACTLY linear in q(u, v) = 1/z!
    let tf = temp_filt_buf[idx];
    let zc = max(0.15, tf.x);
    let qc = 1.0 / zc;
    let sig_q = 0.24 / (zc * zc);
    let hard_q = 0.50 / (zc * zc);
    let inv_sig2 = 1.0 / max(1e-10, sig_q * sig_q);

    var a00: f32 = 0.0; var a01: f32 = 0.0; var a02: f32 = 0.0;
    var a11: f32 = 0.0; var a12: f32 = 0.0; var a22: f32 = 0.0;
    var b0: f32 = 0.0;  var b1: f32 = 0.0;  var b2: f32 = 0.0;
    var cnt: u32 = 0u;

    for (var dy: i32 = -2; dy <= 2; dy = dy + 1) {
        let yy = clamp(i32(gid.y) + dy * st, 0, i32(u.height) - 1);
        let fy = f32(dy);
        for (var dx: i32 = -2; dx <= 2; dx = dx + 1) {
            let xx = clamp(i32(gid.x) + dx * st, 0, i32(u.width) - 1);
            let zn = max(0.15, temp_filt_buf[u32(yy) * u.width + u32(xx)].x);
            let qn = 1.0 / zn;
            let dq = abs(qn - qc);
            if (dq > hard_q) {
                continue;
            }
            let fx = f32(dx);
            let w = exp(-(fx * fx + fy * fy) * (1.0 / 5.5) - dq * dq * inv_sig2);
            a00 = a00 + w;
            a01 = a01 + w * fx;
            a02 = a02 + w * fy;
            a11 = a11 + w * fx * fx;
            a12 = a12 + w * fx * fy;
            a22 = a22 + w * fy * fy;
            b0 = b0 + w * qn;
            b1 = b1 + w * fx * qn;
            b2 = b2 + w * fy * qn;
            cnt = cnt + 1u;
        }
    }

    var final_z = zc;
    if (cnt >= 5u) {
        let sol = solve_3x3_a0(a00, a01, a02, a11 + 0.01, a12, a22 + 0.01, b0, b1, b2);
        if (sol.y > 0.5 && sol.x > 0.03 && abs(sol.x - qc) < hard_q) {
            final_z = 1.0 / sol.x;
        } else {
            final_z = 1.0 / max(0.03, b0 / max(1e-8, a00));
        }
    } else if (a00 > 1e-6) {
        final_z = 1.0 / max(0.03, b0 / max(1e-8, a00));
    }

    curr_depth_meta[idx] = vec4<f32>(final_z, tf.y, tf.z, tf.w);
}
