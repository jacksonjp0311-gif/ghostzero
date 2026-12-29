// ============================================================================
// Pass 5: GhostZero Ghost-Sensor Visualizer (Turbo Depth, 1.5m Lethal Error,
//         Active Beam-Steering Map, Ghost-Unfold Mask Overlay, 3D Shaded!)
// Strictly 4 storage buffers!
// ============================================================================

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> curr_depth_meta: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> gt_buf: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> pulses_pred: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> out_rgba: array<vec4<f32>>;

fn turbo_depth(z: f32) -> vec3<f32> {
    let v = clamp((z - 1.0) / 9.5, 0.0, 1.0);
    let r = clamp(1.65 * v - 0.35, 0.0, 1.0);
    let g = clamp(1.05 - abs(v - 0.44) * 2.15, 0.0, 1.0);
    let b = clamp(1.25 - 1.80 * v, 0.0, 1.0);
    return vec3<f32>(r, g, b);
}

fn magma_err(err_m: f32) -> vec3<f32> {
    let v = clamp(err_m / 1.5, 0.0, 1.0);
    let r = clamp(v * 2.25 - 0.12, 0.0, 1.0);
    let g = clamp(v * 1.55 - 0.35, 0.0, 1.0);
    let b = clamp(0.10 + v * 1.35 - max(0.0, v - 0.55) * 2.0, 0.0, 1.0);
    return vec3<f32>(r, g, b);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let idx = gid.y * u.width + gid.x;
    let dm = curr_depth_meta[idx];
    let gt = gt_buf[idx];
    let pp = pulses_pred[idx];

    let z_show = select(dm.x, gt.x, u.mode == 5u);
    var col = turbo_depth(z_show);

    if (u.view_mode == 1u) {
        // 1.5m Lethal Ghost & Depth Error Heatmap
        col = magma_err(abs(z_show - gt.x));
    } else if (u.view_mode == 2u) {
        // Active Solid-State LiDAR Beam Steering Heatmap
        let np = pp.x;
        let is_wake = (u32(round(pp.w)) & 4u) != 0u;
        if (np < 0.5) {
            col = mix(col * 0.25, vec3<f32>(0.05, 0.09, 0.24), 0.78);
        } else if (np < 1.5) {
            col = mix(col * 0.45, vec3<f32>(0.05, 0.38, 0.48), 0.50);
        } else if (is_wake || np >= 2.5) {
            col = mix(col * 0.55, vec3<f32>(1.0, 0.78, 0.12), 0.86);
        } else {
            col = mix(col * 0.55, vec3<f32>(0.22, 0.78, 0.98), 0.72);
        }
    } else if (u.view_mode == 3u) {
        // Ghost-Sensor Unfolded Barrier Overlay (Cyan = Unfolded Ghost Surface | Violet = Blind-Tracked Dynamic Obstacle)
        col = col * 0.42 + vec3<f32>(0.02, 0.04, 0.09);
        if (dm.z > 0.5) {
            col = mix(col, vec3<f32>(0.0, 0.96, 0.77), 0.78);
        } else if (dm.w > 0.5) {
            col = mix(col, vec3<f32>(0.65, 0.45, 1.0), 0.75);
        }
    } else if (u.view_mode == 4u) {
        // Shaded 3D Metric Geometry Surface (with LiDAR phosphor rim contours!)
        let cb = get_rover_camera(u.time_val, u.cam_yaw, u.cam_pitch, u.cam_dist);
        let st = max(1u, u.width / 320u);
        let xp = min(u.width - 1u, gid.x + st);
        let yp = min(u.height - 1u, gid.y + st);
        let pc = cb.pos + z_show * ray_dir_for_pixel(gid.x, gid.y, u.width, u.height, cb);
        let zpx = select(curr_depth_meta[gid.y * u.width + xp].x, gt_buf[gid.y * u.width + xp].x, u.mode == 5u);
        let zpy = select(curr_depth_meta[yp * u.width + gid.x].x, gt_buf[yp * u.width + gid.x].x, u.mode == 5u);
        let px = cb.pos + zpx * ray_dir_for_pixel(xp, gid.y, u.width, u.height, cb);
        let py = cb.pos + zpy * ray_dir_for_pixel(gid.x, yp, u.width, u.height, cb);
        var n = cross(py - pc, px - pc);
        let nl = length(n);
        n = select(vec3<f32>(0.0, 0.0, 1.0), n / nl, nl > 1e-6);
        if (dot(n, cb.pos - pc) < 0.0) { n = -n; }
        let lit = max(0.15, dot(n, normalize(vec3<f32>(0.35, 0.75, 0.55))));
        let ring = smoothstep(0.92, 0.99, abs(fract(z_show * 1.25) * 2.0 - 1.0));
        var base_c = vec3<f32>(0.10, 0.30, 0.42) * lit + vec3<f32>(0.0, 0.65, 0.55) * ring * 0.45;
        if (dm.z > 0.5) { base_c = mix(base_c, vec3<f32>(0.0, 0.96, 0.77), 0.35); }
        if (dm.w > 0.5) { base_c = mix(base_c, vec3<f32>(0.98, 0.65, 0.18), 0.45); }
        col = clamp(base_c, vec3<f32>(0.0), vec3<f32>(1.0));
    }

    out_rgba[idx] = vec4<f32>(col, z_show);
}
