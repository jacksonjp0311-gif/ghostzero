// ============================================================================
// Pass 3 (v2.0): Law 2 (1D-Pole Straddle) + Law 6 (0D Rain De-Scatter)
//   + Law 5 (Object-Count-Free Signed Innovation Field) + 1.00 MB World Hash!
// Strictly 5 storage buffers! gt_buf NEVER bound!
// ============================================================================

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> unfolded_buf: array<vec4<f32>>;     // (unfolded_z, was_ghost, rain_cand, filled_z)
@group(0) @binding(2) var<storage, read> prev_depth_meta: array<vec4<f32>>;  // (z, hl, was_ghost, was_innov)
@group(0) @binding(3) var<storage, read> scene_state: array<u32>;
@group(0) @binding(4) var<storage, read_write> temp_filt_buf: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> world_hash: array<atomic<u32>>;

// Entry 3a: Exponential 0.85 decay on 1.00 MB 3D World Surfel Hash (binding 5 ONLY!)
@compute @workgroup_size(64, 1, 1)
fn main_hash_decay(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cell = gid.x;
    if (cell >= HASH_SIZE) {
        return;
    }
    let base = cell * 4u;
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        let v = atomicLoad(&world_hash[base + k]);
        atomicStore(&world_hash[base + k], (v * 218u) >> 8u);
    }
}

fn read_unfolded_dense(idx: u32) -> f32 {
    let ub = unfolded_buf[idx];
    return select(ub.w, ub.x, ub.x > 0.0);
}

fn median_3x3_measured(x: u32, y: u32, fallback: f32) -> vec2<f32> {
    var vals: array<f32, 9>;
    var n: u32 = 0u;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        let yy = u32(clamp(i32(y) + dy, 0, i32(u.height) - 1));
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let xx = u32(clamp(i32(x) + dx, 0, i32(u.width) - 1));
            let ub = unfolded_buf[yy * u.width + xx];
            if (ub.x > 0.15 && ub.z < 0.5) { // ignore rain candidates in neighbor median!
                vals[n] = ub.x;
                n = n + 1u;
            }
        }
    }
    if (n == 0u) {
        return vec2<f32>(fallback, 0.0);
    }
    for (var i: u32 = 1u; i < n; i = i + 1u) {
        let key = vals[i];
        var j: i32 = i32(i) - 1;
        while (j >= 0 && vals[u32(j)] > key) {
            vals[u32(j + 1)] = vals[u32(j)];
            j = j - 1;
        }
        vals[u32(j + 1)] = key;
    }
    return vec2<f32>(vals[n / 2u], f32(n));
}

fn median_3x3_unfolded(x: u32, y: u32, fallback: f32) -> f32 {
    var vals: array<f32, 9>;
    var n: u32 = 0u;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        let yy = u32(clamp(i32(y) + dy, 0, i32(u.height) - 1));
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let xx = u32(clamp(i32(x) + dx, 0, i32(u.width) - 1));
            let ub = unfolded_buf[yy * u.width + xx];
            let v = select(ub.w, ub.x, ub.x > 0.0);
            if (v > 0.15 && ub.z < 0.5) {
                vals[n] = v;
                n = n + 1u;
            }
        }
    }
    if (n == 0u) {
        return fallback;
    }
    for (var i: u32 = 1u; i < n; i = i + 1u) {
        let key = vals[i];
        var j: i32 = i32(i) - 1;
        while (j >= 0 && vals[u32(j)] > key) {
            vals[u32(j + 1)] = vals[u32(j)];
            j = j - 1;
        }
        vals[u32(j + 1)] = key;
    }
    return vals[n / 2u];
}

// Entry 3b: Straddle + 0D Rain De-Scatter + Object-Count-Free Signed Innovation SE(3) + 1MB Surfel Hash!
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let idx = gid.y * u.width + gid.x;
    let ub = unfolded_buf[idx];
    var zc = ub.x; // -1.0 if skipped calm pixel
    let was_ghost = ub.y;
    let is_rain_cand = ub.z > 0.5;
    let filled_z = ub.w;

    var pierced_rain = false;

    // 1. Law 2 (1D-Pole-Safe Straddle) + Law 6 (0D Radiometric-Topological Rain De-Scatter)
    if (zc > 0.0 && gid.x > 0u && gid.x + 1u < u.width && gid.y > 0u && gid.y + 1u < u.height) {
        let zu = read_unfolded_dense((gid.y - 1u) * u.width + gid.x);
        let zd = read_unfolded_dense((gid.y + 1u) * u.width + gid.x);
        let vert_sup = (zu > 0.15 && abs(zu - zc) < 0.55) || (zd > 0.15 && abs(zd - zc) < 0.55);

        var z_min: f32 = 999.0;
        var z_max: f32 = -1.0;
        var agree: u32 = 0u;
        for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
            for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                if (dy == 0 && dx == 0) { continue; }
                let nb_ub = unfolded_buf[u32(i32(gid.y) + dy) * u.width + u32(i32(gid.x) + dx)];
                let zn = select(nb_ub.w, nb_ub.x, nb_ub.x > 0.0);
                if (zn <= 0.15 || nb_ub.z > 0.5) { continue; }
                z_min = min(z_min, zn);
                z_max = max(z_max, zn);
                if (abs(zn - zc) < 0.30) { agree = agree + 1u; }
            }
        }

        // Law 6: 0D raindrop backscatter -> fails 1D pole continuity & sits isolated in front of neighbors!
        if (is_rain_cand && agree <= 1u && !vert_sup) {
            let z_m = median_3x3_unfolded(gid.x, gid.y, zc);
            if (zc < z_m - 0.30) {
                zc = z_m;
                pierced_rain = true;
            }
        } else if (was_ghost < 0.5) {
            var fg_sup: u32 = 0u;
            for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
                for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                    let zn = read_unfolded_dense(u32(i32(gid.y) + dy) * u.width + u32(i32(gid.x) + dx));
                    if (zn > 0.15 && abs(zn - z_min) < 0.28) { fg_sup = fg_sup + 1u; }
                }
            }
            if ((z_max - z_min > 0.95) && (fg_sup >= 2u) && (zc > z_min + 0.30) && (zc < z_max - 0.30) && agree <= 1u) {
                zc = z_min; // Conservative robotics safety snap!
            } else if (agree <= 1u && !(vert_sup && zc < z_max - 0.50)) {
                zc = median_3x3_unfolded(gid.x, gid.y, zc);
            }
        }
    }

    let z_use = select(filled_z, zc, zc > 0.0);
    if (u.frame_idx == 0u) {
        temp_filt_buf[idx] = vec4<f32>(max(0.2, z_use), 1.0, was_ghost, 0.0);
        return;
    }

    // 2. SE(3) Ego-Motion Reprojection + Law 5 Object-Count-Free Signed Innovation Field!
    let cb_curr = get_rover_camera(u.time_val, u.cam_yaw, u.cam_pitch, u.cam_dist);
    let cb_prev = get_rover_camera(u.time_val - u.dt_step, u.cam_yaw, u.cam_pitch, u.cam_dist);
    let rd_c = ray_dir_for_pixel(gid.x, gid.y, u.width, u.height, cb_curr);
    let wp = cb_curr.pos + z_use * rd_c;

    let proj = project_to_pixel(wp, cb_prev, u.width, u.height);
    let ix = i32(round(proj.x));
    let iy = i32(round(proj.y));
    var valid = false;
    var z_pred = z_use;
    var phl: f32 = 1.0;
    var is_innov_f: f32 = 0.0;

    if (ix >= 0 && ix < i32(u.width) && iy >= 0 && iy < i32(u.height)) {
        let pm = prev_depth_meta[u32(iy) * u.width + u32(ix)];
        let zp = pm.x;
        if (zp > 0.15 && zp < 28.0) {
            let rd_p = ray_dir_for_pixel(u32(ix), u32(iy), u.width, u.height, cb_prev);
            let p_prev = cb_prev.pos + zp * rd_p;
            let z_p_curr = length(p_prev - cb_curr.pos);
            let d3 = length(p_prev - wp);
            let thresh = 0.16 + 0.012 * z_use * z_use;
            let dz_abs = abs(z_use - z_p_curr);
            let innov_tau = max(0.80, 0.14 * min(z_use, z_p_curr));
            if (d3 < thresh) {
                valid = true;
                z_pred = z_p_curr;
                phl = pm.y;
            } else if (zc > 0.0 && !pierced_rain && was_ghost < 0.5 && dz_abs > innov_tau && min(z_use, z_p_curr) < 6.5) {
                // Moving foreground occlusion front OR freshly uncovered disocclusion wake (ANY number of moving bodies!)
                is_innov_f = 1.0;
            }
        }
    }

    var out_z = z_use;
    var out_hl: f32 = 1.0;
    if (zc < 0.0) {
        // Skipped calm pixel: 3x3 freshly-measured consistency check + exact 2-frame Nyquist refresh (out_hl = 3.0 -> requires 1 measured frame to reach 4.0!)
        let pred_base = select(filled_z, z_pred, valid);
        let mn = median_3x3_measured(gid.x, gid.y, pred_base);
        if (mn.y >= 3.0 && abs(mn.x - pred_base) > 0.35) {
            out_z = mn.x;
            is_innov_f = 1.0;
            out_hl = 1.0;
        } else {
            out_z = pred_base;
            out_hl = 3.0;
        }
    } else if (valid) {
        out_hl = min(20.0, phl + 1.0);
        let alpha = clamp(max(0.16, 1.0 / max(1.0, out_hl)), 0.16, 1.0);
        out_z = mix(z_pred, zc, alpha);
    } else {
        out_z = zc;
        out_hl = 1.0;
    }

    temp_filt_buf[idx] = vec4<f32>(out_z, out_hl, was_ghost, is_innov_f);

    // 3. Rotating 2x2 subsampled deposit & mid-ray free-space carving into 1.00 MB 3D World Surfel Hash!
    if (((gid.x + u.frame_idx) & 1u) == 0u && ((gid.y + (u.frame_idx >> 1u)) & 1u) == 0u && out_z > 0.25 && out_z < 20.0) {
        let p_occ = cb_curr.pos + out_z * rd_c;
        let h_occ = world_hash_idx(p_occ, -rd_c) * 4u;
        if (atomicLoad(&world_hash[h_occ + 0u]) < 65536u) {
            atomicAdd(&world_hash[h_occ + 0u], u32(HASH_FP));
            atomicAdd(&world_hash[h_occ + 2u], u32(clamp((p_occ.y + 4.0) * HASH_FP, 0.0, 65535.0)));
            atomicAdd(&world_hash[h_occ + 3u], 1u);
        }
        let p_free = cb_curr.pos + (out_z * 0.65) * rd_c;
        let h_free = world_hash_idx(p_free, -rd_c) * 4u;
        if (atomicLoad(&world_hash[h_free + 1u]) < 65536u) {
            atomicAdd(&world_hash[h_free + 1u], u32(HASH_FP));
        }
    }
}
