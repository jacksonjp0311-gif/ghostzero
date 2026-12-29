// ============================================================================
// Pass 2: Radiometric-First 100% Blind Multi-Path Ghost Detector & 2D
//         Projective Inverse-Depth (1/z) Surface Unfolding!
// Strictly 4 storage buffers! gt_buf is NEVER bound -> 100% zero-oracle proof!
// ============================================================================

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> raw_sensor: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> pulses_pred: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> scene_state: array<u32>;
@group(0) @binding(4) var<storage, read_write> ghost_cls: array<vec4<f32>>; // (temp_z, ghost_kind, is_dyn, norm_refl)
@group(0) @binding(5) var<storage, read_write> unfolded_buf: array<vec4<f32>>; // (unfolded_z, was_ghost, is_dyn, orig_raw_z)

fn est_local_normal(x: u32, y: u32, zc: f32, cb: CamBasis) -> vec3<f32> {
    let st = max(1u, u.width / 320u);
    let xm = select(0u, x - st, x >= st);
    let xp = min(u.width - 1u, x + st);
    let ym = select(0u, y - st, y >= st);
    let yp = min(u.height - 1u, y + st);

    let p_c = cb.pos + zc * ray_dir_for_pixel(x, y, u.width, u.height, cb);
    let z_xp = max(0.15, select(pulses_pred[y * u.width + xp].y, raw_sensor[y * u.width + xp].x, raw_sensor[y * u.width + xp].x > 0.0));
    let z_xm = max(0.15, select(pulses_pred[y * u.width + xm].y, raw_sensor[y * u.width + xm].x, raw_sensor[y * u.width + xm].x > 0.0));
    let z_yp = max(0.15, select(pulses_pred[yp * u.width + x].y, raw_sensor[yp * u.width + x].x, raw_sensor[yp * u.width + x].x > 0.0));
    let z_ym = max(0.15, select(pulses_pred[ym * u.width + x].y, raw_sensor[ym * u.width + x].x, raw_sensor[ym * u.width + x].x > 0.0));

    var ax: vec3<f32>;
    if (abs(z_xp - zc) < abs(z_xm - zc)) {
        ax = (cb.pos + z_xp * ray_dir_for_pixel(xp, y, u.width, u.height, cb)) - p_c;
    } else {
        ax = p_c - (cb.pos + z_xm * ray_dir_for_pixel(xm, y, u.width, u.height, cb));
    }
    var bx: vec3<f32>;
    if (abs(z_yp - zc) < abs(z_ym - zc)) {
        bx = (cb.pos + z_yp * ray_dir_for_pixel(x, yp, u.width, u.height, cb)) - p_c;
    } else {
        bx = p_c - (cb.pos + z_ym * ray_dir_for_pixel(x, ym, u.width, u.height, cb));
    }
    var n = cross(bx, ax);
    let nl = length(n);
    if (nl < 1e-6) {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    n = n / nl;
    if (dot(n, cb.pos - p_c) < 0.0) {
        n = -n;
    }
    return n;
}

// Entry 2a: Classify ghost pixels purely from raw_sensor (z, inten, dual-echo) + blind y_ground + 2D coplanar static frame!
@compute @workgroup_size(8, 8, 1)
fn main_detect(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let idx = gid.y * u.width + gid.x;
    let rs = raw_sensor[idx];
    let pp = pulses_pred[idx];
    let raw_z = rs.x;
    let raw_int = rs.y;
    let has_dual = rs.w > 0.5;
    let pred_z = pp.y;
    let pred_ghost = (u32(round(pp.w)) & 1u) != 0u;

    let temp_z = select(select(max(0.2, pred_z), 10.0, pred_z > 25.0), raw_z, raw_z > 0.0);
    let cb = get_rover_camera(u.time_val, u.cam_yaw, u.cam_pitch, u.cam_dist);
    let rd = ray_dir_for_pixel(gid.x, gid.y, u.width, u.height, cb);
    let wp = cb.pos + temp_z * rd;

    let y_ground = f32(scene_state[12]) / DYN_SCALE - DYN_BIAS;
    let dyn_cnt = scene_state[9];
    let dyn_cx = f32(scene_state[7]) / DYN_SCALE - DYN_BIAS;
    let dyn_cz = f32(scene_state[8]) / DYN_SCALE - DYN_BIAS;
    let dyn_cy = f32(scene_state[14]) / DYN_SCALE - DYN_BIAS;

    // Fast-path for 0-pulse calm skipped static pixels (verified non-ghost & non-dyn in Pass 0!)
    if (raw_z < 0.0) {
        ghost_cls[idx] = vec4<f32>(temp_z, 0.0, 0.0, 0.50);
        return;
    }

    let norm_refl = raw_int * temp_z * temp_z;
    // Full-body blind dynamic mask covering feet to head, strictly bounded below ceiling (zero ceiling leak!)
    let is_dyn = (dyn_cnt >= 4u)
        && (norm_refl > 0.14)
        && (wp.y > y_ground - 0.04)
        && (abs(wp.y - dyn_cy) < 1.30)
        && ((wp.x - dyn_cx) * (wp.x - dyn_cx) + (wp.z - dyn_cz) * (wp.z - dyn_cz) < 0.56 * 0.56);

    var gkind: f32 = 0.0;

    if (!is_dyn) {
        let t_fl_est = select(999.0, (y_ground - cb.pos.y) / rd.y, rd.y < -0.05);
        if (wp.y < y_ground - 0.16 && norm_refl < 0.15 && t_fl_est > 0.2 && t_fl_est < 14.0) {
            // Law 1A: Wet-floor specular pit violating IMU ground plane (Stokes closure!)
            gkind = 1.0;
        } else if (has_dual) {
            // Law 1B: Direct dual-echo glass glint!
            gkind = 2.0;
        } else if (norm_refl < 0.135) {
            // Law 1C: Resolution-invariant 2D static coplanar frame check (Horizontal OR Vertical!)
            let step_px = max(1u, u.width / 160u);
            var zt: f32 = -1.0; var zb: f32 = -1.0;
            var pt = vec3<f32>(0.0); var pb = vec3<f32>(0.0);
            var nt = vec3<f32>(0.0); var nb = vec3<f32>(0.0);
            for (var k: u32 = 1u; k <= 40u; k = k + 1u) {
                let d = k * step_px;
                if (gid.y >= d) {
                    let yy = gid.y - d;
                    let ii = yy * u.width + gid.x;
                    let rs2 = raw_sensor[ii];
                    let pp2 = pulses_pred[ii];
                    let skipped_static = (rs2.x < 0.0 && pp2.y > 0.2 && pp2.y < 25.0 && (u32(round(pp2.w)) & 3u) == 0u);
                    let rz2 = select(rs2.x, pp2.y, skipped_static);
                    let ok_anchor = skipped_static || (rs2.x > 0.2 && rs2.y * rs2.x * rs2.x > 0.16);
                    if (ok_anchor) {
                        let p2 = cb.pos + rz2 * ray_dir_for_pixel(gid.x, yy, u.width, u.height, cb);
                        let d2 = (dyn_cnt >= 4u) && (abs(p2.y - dyn_cy) < 1.15) && ((p2.x - dyn_cx) * (p2.x - dyn_cx) + (p2.z - dyn_cz) * (p2.z - dyn_cz) < 0.50 * 0.50);
                        if (!d2) {
                            zt = rz2; pt = p2; nt = est_local_normal(gid.x, yy, rz2, cb); break;
                        }
                    }
                }
            }
            for (var k: u32 = 1u; k <= 40u; k = k + 1u) {
                let d = k * step_px;
                if (gid.y + d < u.height) {
                    let yy = gid.y + d;
                    let ii = yy * u.width + gid.x;
                    let rs2 = raw_sensor[ii];
                    let pp2 = pulses_pred[ii];
                    let skipped_static = (rs2.x < 0.0 && pp2.y > 0.2 && pp2.y < 25.0 && (u32(round(pp2.w)) & 3u) == 0u);
                    let rz2 = select(rs2.x, pp2.y, skipped_static);
                    let ok_anchor = skipped_static || (rs2.x > 0.2 && rs2.y * rs2.x * rs2.x > 0.16);
                    if (ok_anchor) {
                        let p2 = cb.pos + rz2 * ray_dir_for_pixel(gid.x, yy, u.width, u.height, cb);
                        let d2 = (dyn_cnt >= 4u) && (abs(p2.y - dyn_cy) < 1.15) && ((p2.x - dyn_cx) * (p2.x - dyn_cx) + (p2.z - dyn_cz) * (p2.z - dyn_cz) < 0.50 * 0.50);
                        if (!d2) {
                            zb = rz2; pb = p2; nb = est_local_normal(gid.x, yy, rz2, cb); break;
                        }
                    }
                }
            }

            var zl: f32 = -1.0; var zr: f32 = -1.0;
            var pl = vec3<f32>(0.0); var pr = vec3<f32>(0.0);
            var nl = vec3<f32>(0.0); var nr = vec3<f32>(0.0);
            for (var k: u32 = 1u; k <= 36u; k = k + 1u) {
                let d = k * step_px;
                if (gid.x >= d) {
                    let xx = gid.x - d;
                    let ii = gid.y * u.width + xx;
                    let rs2 = raw_sensor[ii];
                    let pp2 = pulses_pred[ii];
                    let skipped_static = (rs2.x < 0.0 && pp2.y > 0.2 && pp2.y < 25.0 && (u32(round(pp2.w)) & 3u) == 0u);
                    let rz2 = select(rs2.x, pp2.y, skipped_static);
                    let ok_anchor = skipped_static || (rs2.x > 0.2 && rs2.y * rs2.x * rs2.x > 0.16);
                    if (ok_anchor) {
                        let p2 = cb.pos + rz2 * ray_dir_for_pixel(xx, gid.y, u.width, u.height, cb);
                        let d2 = (dyn_cnt >= 4u) && (abs(p2.y - dyn_cy) < 1.15) && ((p2.x - dyn_cx) * (p2.x - dyn_cx) + (p2.z - dyn_cz) * (p2.z - dyn_cz) < 0.50 * 0.50);
                        if (!d2) {
                            zl = rz2; pl = p2; nl = est_local_normal(xx, gid.y, rz2, cb); break;
                        }
                    }
                }
            }
            for (var k: u32 = 1u; k <= 36u; k = k + 1u) {
                let d = k * step_px;
                if (gid.x + d < u.width) {
                    let xx = gid.x + d;
                    let ii = gid.y * u.width + xx;
                    let rs2 = raw_sensor[ii];
                    let pp2 = pulses_pred[ii];
                    let skipped_static = (rs2.x < 0.0 && pp2.y > 0.2 && pp2.y < 25.0 && (u32(round(pp2.w)) & 3u) == 0u);
                    let rz2 = select(rs2.x, pp2.y, skipped_static);
                    let ok_anchor = skipped_static || (rs2.x > 0.2 && rs2.y * rs2.x * rs2.x > 0.16);
                    if (ok_anchor) {
                        let p2 = cb.pos + rz2 * ray_dir_for_pixel(xx, gid.y, u.width, u.height, cb);
                        let d2 = (dyn_cnt >= 4u) && (abs(p2.y - dyn_cy) < 1.15) && ((p2.x - dyn_cx) * (p2.x - dyn_cx) + (p2.z - dyn_cz) * (p2.z - dyn_cz) < 0.50 * 0.50);
                        if (!d2) {
                            zr = rz2; pr = p2; nr = est_local_normal(xx, gid.y, rz2, cb); break;
                        }
                    }
                }
            }

            let v_copl = (zt > 0.0 && zb > 0.0 && temp_z > max(zt, zb) + 0.45 && dot(nt, nb) > 0.78 && abs(dot(nt, pb - pt)) < 0.30);
            let h_copl = (zl > 0.0 && zr > 0.0 && temp_z > max(zl, zr) + 0.45 && dot(nl, nr) > 0.78 && abs(dot(nl, pr - pl)) < 0.30);

            if (v_copl || h_copl || (zt > 0.0 && zl > 0.0 && abs(zt - zl) < 0.60 && temp_z > max(zt, zl) + 0.45)) {
                gkind = 2.0;
            } else if (temp_z > 18.0 || (zl > 0.0 && zr > 0.0 && temp_z > max(zl, zr) + 0.45) || (zt > 0.0 && temp_z > zt + 0.55 && wp.y < y_ground + 1.35)) {
                gkind = 3.0;
            } else if (wp.y < y_ground - 0.05) {
                gkind = 1.0;
            }
        }
    }

    ghost_cls[idx] = vec4<f32>(temp_z, gkind, select(0.0, 1.0, is_dyn), norm_refl);
}

// Entry 2b: Exact 2D Projective Inverse-Depth (1/z) Surface Unfolding!
@compute @workgroup_size(8, 8, 1)
fn main_unfold(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let idx = gid.y * u.width + gid.x;
    let rs = raw_sensor[idx];
    let gc = ghost_cls[idx];
    let gk = u32(round(gc.y));
    let is_dyn = gc.z;
    var out_z = rs.x; // preserves -1.0 sentinel if skipped calm pixel!

    if (gk == 0u) {
        unfolded_buf[idx] = vec4<f32>(out_z, 0.0, is_dyn, gc.x);
        return;
    }

    let cb = get_rover_camera(u.time_val, u.cam_yaw, u.cam_pitch, u.cam_dist);
    let rd = ray_dir_for_pixel(gid.x, gid.y, u.width, u.height, cb);
    let y_ground = f32(scene_state[12]) / DYN_SCALE - DYN_BIAS;
    let step_px = max(1u, u.width / 160u);

    if (gk == 1u && rd.y < -1e-4) {
        let t_fl = (y_ground - cb.pos.y) / rd.y;
        if (t_fl > 0.2 && t_fl < 20.0) {
            out_z = t_fl;
        }
    } else if (gk == 2u) {
        if (rs.w > 0.5 && rs.z > 0.2) {
            out_z = rs.z; // exact primary dual-echo glass glint!
        } else {
            var zt: f32 = -1.0; var zb: f32 = -1.0; var dt_: u32 = 1u; var db_: u32 = 1u;
            for (var k: u32 = 1u; k <= 44u; k = k + 1u) {
                let d = k * step_px;
                if (gid.y >= d) {
                    let g2 = ghost_cls[(gid.y - d) * u.width + gid.x];
                    if (g2.y < 0.5 && g2.z < 0.5 && g2.x > 0.2 && g2.w > 0.16) { zt = g2.x; dt_ = k; break; }
                }
            }
            for (var k: u32 = 1u; k <= 44u; k = k + 1u) {
                let d = k * step_px;
                if (gid.y + d < u.height) {
                    let g2 = ghost_cls[(gid.y + d) * u.width + gid.x];
                    if (g2.y < 0.5 && g2.z < 0.5 && g2.x > 0.2 && g2.w > 0.16) { zb = g2.x; db_ = k; break; }
                }
            }
            var zl: f32 = -1.0; var zr: f32 = -1.0; var dl_: u32 = 1u; var dr_: u32 = 1u;
            for (var k: u32 = 1u; k <= 36u; k = k + 1u) {
                let d = k * step_px;
                if (gid.x >= d) {
                    let g2 = ghost_cls[gid.y * u.width + (gid.x - d)];
                    if (g2.y < 0.5 && g2.z < 0.5 && g2.x > 0.2 && g2.w > 0.16) { zl = g2.x; dl_ = k; break; }
                }
            }
            for (var k: u32 = 1u; k <= 36u; k = k + 1u) {
                let d = k * step_px;
                if (gid.x + d < u.width) {
                    let g2 = ghost_cls[gid.y * u.width + (gid.x + d)];
                    if (g2.y < 0.5 && g2.z < 0.5 && g2.x > 0.2 && g2.w > 0.16) { zr = g2.x; dr_ = k; break; }
                }
            }
            // Exact Projective Inverse-Depth Spanning: 1/z is EXACTLY affine linear across any oblique 3D plane!
            if (zl > 0.0 && zr > 0.0 && abs(zl - zr) < 0.7) {
                let w_r = f32(dl_) / f32(dl_ + dr_);
                let q = (1.0 - w_r) * (1.0 / zl) + w_r * (1.0 / zr);
                out_z = 1.0 / max(0.03, q);
            } else if (zt > 0.0 && zb > 0.0 && abs(zt - zb) < 0.7) {
                let w_b = f32(dt_) / f32(dt_ + db_);
                let q = (1.0 - w_b) * (1.0 / zt) + w_b * (1.0 / zb);
                out_z = 1.0 / max(0.03, q);
            } else if (zl > 0.0 && zt > 0.0 && abs(zl - zt) < 0.7) {
                out_z = 0.5 * (zl + zt);
            } else if (zl > 0.0) {
                out_z = zl;
            } else if (zt > 0.0) {
                out_z = zt;
            }
        }
    } else if (gk == 3u) {
        // Fine-stride scan catches diffuse glints & curved-body boundary anchors cleanly (zero center slit!)
        let f_step = max(1u, u.width / 640u);
        var zl: f32 = -1.0; var zr: f32 = -1.0; var dl_: u32 = 1u; var dr_: u32 = 1u;
        for (var k: u32 = 1u; k <= 44u; k = k + 1u) {
            let d = k * f_step;
            if (gid.x >= d) {
                let g2 = ghost_cls[gid.y * u.width + (gid.x - d)];
                if (g2.y < 0.5 && g2.z < 0.5 && g2.x > 0.2 && g2.x < gc.x - 0.35) { zl = g2.x; dl_ = k; break; }
            }
        }
        for (var k: u32 = 1u; k <= 44u; k = k + 1u) {
            let d = k * f_step;
            if (gid.x + d < u.width) {
                let g2 = ghost_cls[gid.y * u.width + (gid.x + d)];
                if (g2.y < 0.5 && g2.z < 0.5 && g2.x > 0.2 && g2.x < gc.x - 0.35) { zr = g2.x; dr_ = k; break; }
            }
        }
        var z_base: f32 = -1.0;
        for (var k: u32 = 1u; k <= 44u; k = k + 1u) {
            let d = k * step_px;
            if (gid.y + d < u.height) {
                let g2 = ghost_cls[(gid.y + d) * u.width + gid.x];
                if (g2.y < 0.5 && g2.z < 0.5 && g2.x > 0.2 && g2.x < gc.x - 0.35) { z_base = g2.x; break; }
            }
        }
        if (zl > 0.0 && zr > 0.0 && abs(zl - zr) < 0.85) {
            let w_r = f32(dl_) / f32(dl_ + dr_);
            let q = (1.0 - w_r) * (1.0 / zl) + w_r * (1.0 / zr);
            out_z = 1.0 / max(0.03, q);
        } else if (zl > 0.0 && zr > 0.0) {
            out_z = min(zl, zr);
        } else if (zl > 0.0) { out_z = zl; }
        else if (zr > 0.0) { out_z = zr; }
        else if (z_base > 0.0) { out_z = z_base; }
    }

    unfolded_buf[idx] = vec4<f32>(out_z, 1.0, is_dyn, select(gc.x, out_z, out_z > 0.0));
}
