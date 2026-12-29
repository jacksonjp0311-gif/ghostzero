"""Pure-NumPy zero-weight GhostZero depth perception engine for ROS 2, RealSense, OAK-D, and LiDAR."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np


@dataclass
class GhostZeroResult:
    """Output bundle from one frame of GhostZeroDepthFilter."""

    depth_m: np.ndarray
    ghost_mask: np.ndarray
    flying_mask: np.ndarray
    beam_priority: np.ndarray
    telemetry: Dict[str, float]


def _default_intrinsics(h: int, w: int, fov_y_deg: float = 54.0) -> np.ndarray:
    fy = 0.5 * float(h) / np.tan(0.5 * np.deg2rad(fov_y_deg))
    fx = fy
    cx = 0.5 * float(w - 1)
    cy = 0.5 * float(h - 1)
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def _camera_rays_world(
    h: int,
    w: int,
    K: np.ndarray,
    R_world_cam: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return unit or pinhole camera-frame rays rotated into world frame (OpenCV +Z fwd, +X right, -Y up or +Y down).

    Convention: camera +Z forward, +X right, +Y up (matching GhostZero WGSL/robotics frame)
    when K has standard positive focal lengths; v=0 is top of image (+Y), v=H-1 is bottom (-Y).
    """
    u = np.arange(w, dtype=np.float64)[None, :]
    v = np.arange(h, dtype=np.float64)[:, None]
    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])
    rx = (u - cx) / max(fx, 1e-6)
    ry = (cy - v) / max(fy, 1e-6)
    rz = np.ones((h, w), dtype=np.float64)
    rays = np.stack([np.broadcast_to(rx, (h, w)), np.broadcast_to(ry, (h, w)), rz], axis=-1)
    if R_world_cam is not None:
        rays = np.einsum("ij,hwj->hwi", R_world_cam.astype(np.float64), rays)
    return rays


def estimate_imu_ground_plane(
    depth_m: np.ndarray,
    K: Optional[np.ndarray] = None,
    R_world_cam: Optional[np.ndarray] = None,
    cam_pos_world: Optional[np.ndarray] = None,
) -> float:
    """Blindly estimate the dominant ground plane elevation y_ground from the lower image band."""
    z = np.asarray(depth_m, dtype=np.float64)
    h, w = z.shape
    if K is None:
        K = _default_intrinsics(h, w)
    rays = _camera_rays_world(h, w, K, R_world_cam)
    cam_y = 0.0 if cam_pos_world is None else float(cam_pos_world[1])
    y_world = cam_y + rays[..., 1] * z

    y_start = int(0.55 * h)
    sub_z = z[y_start:, :]
    sub_y = y_world[y_start:, :]
    valid = (sub_z > 0.4) & (sub_z < 30.0) & np.isfinite(sub_z) & (sub_y < cam_y - 0.15)
    vals = sub_y[valid]
    if vals.size < 32:
        return cam_y - 1.5

    lo, hi = np.percentile(vals, [5.0, 95.0])
    if hi - lo < 0.05:
        return float(np.median(vals))
    bins = np.linspace(lo, hi, 96)
    hist, edges = np.histogram(vals, bins=bins)
    # Dominant upper mode near ground elevation (wet puddles lie below true ground)
    peak = int(np.argmax(hist))
    return float(0.5 * (edges[peak] + edges[peak + 1]))


def detect_and_unfold_multipath_ghosts(
    depth_m: np.ndarray,
    intensity: Optional[np.ndarray] = None,
    K: Optional[np.ndarray] = None,
    R_world_cam: Optional[np.ndarray] = None,
    cam_pos_world: Optional[np.ndarray] = None,
    y_ground: Optional[float] = None,
    step_px: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Law 1: Radiometric-First Multi-Path Ghost Detection & Projective 1/z Unfolding.

    Must run FIRST on raw (depth_m, intensity) before spatial filtering so the physical
    pairing between returned range z and range-compensated intensity I * r^2 stays intact.
    """
    z = np.asarray(depth_m, dtype=np.float64).copy()
    h, w = z.shape
    if K is None:
        K = _default_intrinsics(h, w)
    rays = _camera_rays_world(h, w, K, R_world_cam)
    cam_pos = np.zeros(3, dtype=np.float64) if cam_pos_world is None else np.asarray(cam_pos_world, dtype=np.float64)
    if y_ground is None:
        y_ground = estimate_imu_ground_plane(z, K, R_world_cam, cam_pos)

    if step_px is None:
        step_px = max(1, w // 160)

    valid = (z > 0.15) & (z < 60.0) & np.isfinite(z)
    y_world = cam_pos[1] + rays[..., 1] * z
    # Distance to ground plane along ray if ray points downward
    ray_y = rays[..., 1]
    z_ground = np.where(ray_y < -0.02, (y_ground - cam_pos[1]) / np.minimum(ray_y, -1e-4), 1e6)
    z_ground = np.clip(z_ground, 0.2, 60.0)

    # 1. Stokes Ground-Closure Test: subsurface reflection below IMU ground plane
    below_ground = valid & (ray_y < -0.025) & (y_world < y_ground - 0.18) & (z > z_ground + 0.35)

    # 2. Radiometric I * r^2 attenuation signature (if intensity is supplied)
    if intensity is not None:
        inten = np.asarray(intensity, dtype=np.float64)
        ray_len2 = np.sum(rays * rays, axis=-1)
        r2 = (z * z) * ray_len2
        ir2 = inten * r2
        med_ir2 = float(np.median(ir2[valid])) if np.any(valid) else 1.0
        low_radiometry = ir2 < 0.22 * max(med_ir2, 1e-6)
    else:
        low_radiometry = np.ones((h, w), dtype=bool)

    # 3. 2D Coplanar Frame Enclosure (asymmetric scan to exact left/right/top/bottom frames)
    enclosed_glass = np.zeros((h, w), dtype=bool)
    unfolded_q = np.zeros((h, w), dtype=np.float64)

    max_span = min(max(24, w // 3), 240)
    cand_mask = valid & low_radiometry & (~below_ground)
    cand_ys, cand_xs = np.nonzero(cand_mask)

    if cand_ys.size > 0:
        # Vectorized asymmetric left/right/top/bottom first-foreground-frame bracket
        n_c = cand_ys.size
        zc = z[cand_ys, cand_xs]
        zl = np.zeros(n_c, dtype=np.float64)
        zr = np.zeros(n_c, dtype=np.float64)
        dl = np.zeros(n_c, dtype=np.float64)
        dr = np.zeros(n_c, dtype=np.float64)
        found_l = np.zeros(n_c, dtype=bool)
        found_r = np.zeros(n_c, dtype=bool)

        zt = np.zeros(n_c, dtype=np.float64)
        zb = np.zeros(n_c, dtype=np.float64)
        dt = np.zeros(n_c, dtype=np.float64)
        db = np.zeros(n_c, dtype=np.float64)
        found_t = np.zeros(n_c, dtype=bool)
        found_b = np.zeros(n_c, dtype=bool)

        jump_thresh = np.maximum(0.55, 0.12 * zc)
        for s in range(step_px, max_span + 1, step_px):
            # Left
            rem_l = (~found_l) & (cand_xs >= s)
            if np.any(rem_l):
                idx = np.nonzero(rem_l)[0]
                zs = z[cand_ys[idx], cand_xs[idx] - s]
                hit = (zs > 0.2) & (zc[idx] - zs > jump_thresh[idx])
                if np.any(hit):
                    hi_idx = idx[hit]
                    zl[hi_idx] = zs[hit]
                    dl[hi_idx] = float(s)
                    found_l[hi_idx] = True
            # Right
            rem_r = (~found_r) & (cand_xs + s < w)
            if np.any(rem_r):
                idx = np.nonzero(rem_r)[0]
                zs = z[cand_ys[idx], cand_xs[idx] + s]
                hit = (zs > 0.2) & (zc[idx] - zs > jump_thresh[idx])
                if np.any(hit):
                    hi_idx = idx[hit]
                    zr[hi_idx] = zs[hit]
                    dr[hi_idx] = float(s)
                    found_r[hi_idx] = True
            # Top
            rem_t = (~found_t) & (cand_ys >= s)
            if np.any(rem_t):
                idx = np.nonzero(rem_t)[0]
                zs = z[cand_ys[idx] - s, cand_xs[idx]]
                hit = (zs > 0.2) & (zc[idx] - zs > jump_thresh[idx])
                if np.any(hit):
                    hi_idx = idx[hit]
                    zt[hi_idx] = zs[hit]
                    dt[hi_idx] = float(s)
                    found_t[hi_idx] = True
            # Bottom
            rem_b = (~found_b) & (cand_ys + s < h)
            if np.any(rem_b):
                idx = np.nonzero(rem_b)[0]
                zs = z[cand_ys[idx] + s, cand_xs[idx]]
                hit = (zs > 0.2) & (zc[idx] - zs > jump_thresh[idx])
                if np.any(hit):
                    hi_idx = idx[hit]
                    zb[hi_idx] = zs[hit]
                    db[hi_idx] = float(s)
                    found_b[hi_idx] = True

        copl_h = found_l & found_r & (np.abs(zl - zr) < 0.45 + 0.08 * np.minimum(zl, zr))
        copl_v = found_t & found_b & (np.abs(zt - zb) < 0.45 + 0.08 * np.minimum(zt, zb))
        # Projective 1/z linear interpolation across exact frame distances!
        qh = np.where(copl_h, (dr / np.maximum(zl, 0.2) + dl / np.maximum(zr, 0.2)) / np.maximum(dl + dr, 1.0), 0.0)
        qv = np.where(copl_v, (db / np.maximum(zt, 0.2) + dt / np.maximum(zb, 0.2)) / np.maximum(dt + db, 1.0), 0.0)

        is_enc = (copl_h & copl_v) | (copl_h & (intensity is not None))
        q_est = np.where(copl_h & copl_v, 0.5 * (qh + qv), np.where(copl_h, qh, qv))
        enclosed_glass[cand_ys[is_enc], cand_xs[is_enc]] = True
        unfolded_q[cand_ys[is_enc], cand_xs[is_enc]] = q_est[is_enc]

    ghost_mask = below_ground | enclosed_glass
    z_out = z.copy()

    # Unfold wet-puddle / floor multi-path echoes onto the physical ground plane
    z_out = np.where(below_ground, z_ground, z_out)
    # Unfold framed glass / specular echoes onto the projective 1/z frame plane
    glass_only = enclosed_glass & (~below_ground) & (unfolded_q > 1e-4)
    z_out = np.where(glass_only, 1.0 / np.maximum(unfolded_q, 1e-4), z_out)
    return z_out.astype(np.float32), ghost_mask


def unfold_frameless_glass_radar(
    depth_m: np.ndarray,
    intensity: Optional[np.ndarray],
    radar_uvz: np.ndarray,
    exclude_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Law 7: Zero-Weight Sparse 4D mmWave Radar Projective 1/z Plane Anchoring.

    Fits an exact 3-DOF projective inverse-depth plane q(u, v) = a0 + a1*u + a2*v via Huber IRLS
    strictly over sparse radar hits that land on low-reflectance specular mismatches (z_lidar > z_radar + 0.55m),
    unfolding frameless infinite glass walls across the entire FOV with 0.0 MB neural weights.
    """
    z = np.asarray(depth_m, dtype=np.float64)
    h, w = z.shape
    pts = np.asarray(radar_uvz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] < 3:
        return z.astype(np.float32), np.zeros((h, w), dtype=bool)

    valid = (z > 0.15) & (z < 60.0) & np.isfinite(z)
    if intensity is not None:
        inten = np.asarray(intensity, dtype=np.float64)
        nr = inten * (z * z)
        # Use 85th percentile diffuse reference so even a giant frameless glass wall filling >50% FOV is caught!
        ref_nr = float(np.percentile(nr[valid], 85.0)) if np.any(valid) else 1.0
        low_r = nr < 0.25 * max(ref_nr, 1e-6)
    else:
        low_r = np.ones((h, w), dtype=bool)

    excl = np.zeros((h, w), dtype=bool) if exclude_mask is None else np.asarray(exclude_mask, dtype=bool)
    us, vs, qs = [], [], []
    for rx, ry, rz in pts[:, :3]:
        ix, iy = int(round(rx)), int(round(ry))
        if ix < 0 or ix >= w or iy < 0 or iy >= h or rz <= 0.25:
            continue
        y0, y1 = max(0, iy - 2), min(h, iy + 3)
        x0, x1 = max(0, ix - 2), min(w, ix + 3)
        sub_ok = (~excl[y0:y1, x0:x1]) & low_r[y0:y1, x0:x1] & (z[y0:y1, x0:x1] > rz + 0.55)
        if float(np.mean(sub_ok)) >= 0.40:
            us.append(rx / float(w))
            vs.append(ry / float(h))
            qs.append(1.0 / rz)

    if len(us) < 3:
        return z.astype(np.float32), np.zeros((h, w), dtype=bool)

    U = np.array(us)
    V = np.array(vs)
    Q = np.array(qs)
    X = np.stack([np.ones_like(U), U, V], axis=-1)
    wt = np.ones_like(Q)
    coef = np.zeros(3)
    for _ in range(4):
        WX = X * wt[:, None]
        A = WX.T @ X + np.diag([1e-6, 1e-4, 1e-4])
        coef = np.linalg.solve(A, WX.T @ Q)
        wt = 1.0 / np.maximum(0.015, np.abs(X @ coef - Q))

    uu_n, vv_n = np.meshgrid(np.arange(w, dtype=np.float64) / float(w), np.arange(h, dtype=np.float64) / float(h))
    q_pl = coef[0] + coef[1] * uu_n + coef[2] * vv_n
    z_pl = 1.0 / np.maximum(0.03, q_pl)
    gl_mask = valid & (~excl) & low_r & (z > z_pl + 0.45) & (z_pl > 0.4) & (z_pl < 20.0)
    z_out = np.where(gl_mask, z_pl, z)
    return z_out.astype(np.float32), gl_mask


def pierce_atmospheric_rain(
    depth_m: np.ndarray,
    intensity: Optional[np.ndarray] = None,
    max_rain_range_m: float = 4.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Law 6: Radiometric-Topological 0D Rain / Fog Backscatter De-Scattering.

    Rejects isolated close-range ultra-low-reflectance 0D droplets while keeping 1D continuous
    vertical thin poles (vert_sup) 100% intact.
    """
    z = np.asarray(depth_m, dtype=np.float64)
    h, w = z.shape
    zp = np.pad(z, 1, mode="edge")
    zc = zp[1:-1, 1:-1]
    zu = zp[:-2, 1:-1]
    zd = zp[2:, 1:-1]
    vert_sup = (np.abs(zu - zc) < 0.50) | (np.abs(zd - zc) < 0.50)

    nbrs = np.stack(
        [
            zp[:-2, :-2], zp[:-2, 1:-1], zp[:-2, 2:],
            zp[1:-1, :-2],               zp[1:-1, 2:],
            zp[2:, :-2],  zp[2:, 1:-1],  zp[2:, 2:],
        ],
        axis=0,
    )
    z_med = np.median(nbrs, axis=0)
    agree = np.sum(np.abs(nbrs - zc[None, ...]) < 0.30, axis=0)

    if intensity is not None:
        inten = np.asarray(intensity, dtype=np.float64)
        nr = inten * (zc * zc)
        valid = (zc > 0.2) & np.isfinite(zc)
        med_nr = float(np.median(nr[valid])) if np.any(valid) else 1.0
        low_drop = nr < 0.12 * max(med_nr, 1e-6)
    else:
        low_drop = np.ones((h, w), dtype=bool)

    rain_mask = low_drop & (zc < max_rain_range_m) & (agree <= 1) & (~vert_sup) & (zc < z_med - 0.35)
    z_out = np.where(rain_mask, z_med, zc)
    return z_out.astype(np.float32), rain_mask


def straddle_flying_pixel_gate(
    depth_m: np.ndarray,
    ghost_mask: Optional[np.ndarray] = None,
    jump_ratio: float = 0.14,
) -> Tuple[np.ndarray, np.ndarray]:
    """Law 2: 1D-Topology + Macro-Edge Convex-Straddle Flying-Pixel Gate.

    Rejects mixed-beam edge returns that lie strictly in the interior of a foreground/background
    depth jump while preserving 1-pixel vertical/horizontal thin poles & cables.
    """
    z = np.asarray(depth_m, dtype=np.float64)
    h, w = z.shape
    zp = np.pad(z, 1, mode="edge")

    zc = zp[1:-1, 1:-1]
    zl = zp[1:-1, :-2]
    zr = zp[1:-1, 2:]
    zt = zp[:-2, 1:-1]
    zb = zp[2:, 1:-1]

    # 1D continuity test (vertical pole or horizontal cable stays unbroken along 1 axis!)
    tol_1d = 0.12 + 0.03 * zc
    vert_pole = (np.abs(zc - zt) < tol_1d) & (np.abs(zc - zb) < tol_1d)
    horiz_wire = (np.abs(zc - zl) < tol_1d) & (np.abs(zc - zr) < tol_1d)
    is_1d_structure = vert_pole | horiz_wire

    # Macro-edge convex straddle along horizontal OR vertical axis
    lo_h = np.minimum(zl, zr)
    hi_h = np.maximum(zl, zr)
    gap_h = hi_h - lo_h
    straddle_h = (gap_h > jump_ratio * lo_h + 0.35) & (zc > lo_h + 0.15 * gap_h) & (zc < hi_h - 0.15 * gap_h)

    lo_v = np.minimum(zt, zb)
    hi_v = np.maximum(zt, zb)
    gap_v = hi_v - lo_v
    straddle_v = (gap_v > jump_ratio * lo_v + 0.35) & (zc > lo_v + 0.15 * gap_v) & (zc < hi_v - 0.15 * gap_v)

    # Also catch 2-pixel isolated spikes floating between foreground & background in 3x3
    nbrs = np.stack(
        [
            zp[:-2, :-2], zp[:-2, 1:-1], zp[:-2, 2:],
            zp[1:-1, :-2],               zp[1:-1, 2:],
            zp[2:, :-2],  zp[2:, 1:-1],  zp[2:, 2:],
        ],
        axis=0,
    )
    n_min = np.min(nbrs, axis=0)
    n_max = np.max(nbrs, axis=0)
    n_gap = n_max - n_min
    straddle_3x3 = (
        (n_gap > jump_ratio * n_min + 0.40)
        & (zc > n_min + 0.18 * n_gap)
        & (zc < n_max - 0.18 * n_gap)
    )

    flying_mask = (straddle_h | straddle_v | straddle_3x3) & (~is_1d_structure)
    if ghost_mask is not None:
        flying_mask &= ~np.asarray(ghost_mask, dtype=bool)

    # Snap flying pixel strictly to nearer/farther valid mode (nearest neighbor in 1/z space)
    snap_h = np.where(np.abs(zc - lo_h) <= np.abs(zc - hi_h), lo_h, hi_h)
    snap_v = np.where(np.abs(zc - lo_v) <= np.abs(zc - hi_v), lo_v, hi_v)
    snap_3 = np.where(np.abs(zc - n_min) <= np.abs(zc - n_max), n_min, n_max)
    snapped = np.where(straddle_h, snap_h, np.where(straddle_v, snap_v, snap_3))

    z_out = np.where(flying_mask, snapped, zc)
    return z_out.astype(np.float32), flying_mask


def em_wltr_inverse_depth(
    depth_m: np.ndarray,
    radius: int = 2,
    metric_cutoff_m: float = 0.50,
    spatial_sigma: float = 1.6,
) -> np.ndarray:
    """Law 3: Projective Inverse-Depth Local Tangent Regression (EM-WLTR in q = 1/z).

    In projective pinhole coordinates (u, v), every planar 3D surface (including an 86-degree
    grazing road or angled corridor wall) is EXACTLY linear in q(u, v) = 1 / z(u, v):
        q(u, v) = a0 + a1 * du + a2 * dv
    Solving the weighted 3x3 normal equations in q-space gives zero grazing bias while
    strictly respecting pure metric depth discontinuities (hard_q = metric_cutoff_m / z^2).
    """
    z = np.asarray(depth_m, dtype=np.float64)
    h, w = z.shape
    valid = (z > 0.15) & (z < 80.0) & np.isfinite(z)
    z_safe = np.where(valid, z, 1.0)
    q = 1.0 / z_safe

    qp = np.pad(q, radius, mode="edge")
    vp = np.pad(valid.astype(np.float64), radius, mode="constant", constant_values=0.0)

    # Pure metric cutoff mapped to q = 1/z space: |dq| <= metric_cutoff_m / z^2
    hard_q = metric_cutoff_m / (z_safe * z_safe)
    sigma_q = np.maximum(0.32 * hard_q, 1e-5)

    # Accumulate symmetric 3x3 normal matrix A = sum w * [1, du, dv]^T [1, du, dv] and RHS b
    s00 = np.zeros((h, w), dtype=np.float64)
    s01 = np.zeros((h, w), dtype=np.float64)
    s02 = np.zeros((h, w), dtype=np.float64)
    s11 = np.zeros((h, w), dtype=np.float64)
    s12 = np.zeros((h, w), dtype=np.float64)
    s22 = np.zeros((h, w), dtype=np.float64)
    b0 = np.zeros((h, w), dtype=np.float64)
    b1 = np.zeros((h, w), dtype=np.float64)
    b2 = np.zeros((h, w), dtype=np.float64)

    inv_2sig2 = 0.5 / max(spatial_sigma * spatial_sigma, 1e-6)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            qn = qp[radius + dy : radius + dy + h, radius + dx : radius + dx + w]
            vn = vp[radius + dy : radius + dy + h, radius + dx : radius + dx + w]
            dq = np.abs(qn - q)
            in_gate = (dq <= hard_q) & (vn > 0.5)
            w_sp = np.exp(-(dx * dx + dy * dy) * inv_2sig2)
            # Tukey/Cauchy robust metric weight in q-space
            u_r = dq / sigma_q
            w_rg = 1.0 / (1.0 + u_r * u_r)
            wt = np.where(in_gate, w_sp * w_rg, 0.0)

            s00 += wt
            s01 += wt * dx
            s02 += wt * dy
            s11 += wt * (dx * dx)
            s12 += wt * (dx * dy)
            s22 += wt * (dy * dy)
            b0 += wt * qn
            b1 += wt * (dx * qn)
            b2 += wt * (dy * qn)

    # Exact 3x3 Cramer solve for a0 = q_hat(0, 0) with Tikhonov ridge for rank-1 thin poles
    ridge = 1e-4
    a11 = s11 + ridge
    a22 = s22 + ridge
    det = (
        s00 * (a11 * a22 - s12 * s12)
        - s01 * (s01 * a22 - s12 * s02)
        + s02 * (s01 * s12 - a11 * s02)
    )
    num0 = (
        b0 * (a11 * a22 - s12 * s12)
        - s01 * (b1 * a22 - s12 * b2)
        + s02 * (b1 * s12 - a11 * b2)
    )

    q_wmean = b0 / np.maximum(s00, 1e-9)
    well_cond = (np.abs(det) > 1e-9) & (s00 > 1.2)
    q_fit = np.where(well_cond, num0 / np.where(well_cond, det, 1.0), q_wmean)
    # Clamp strictly within local metric envelope for mathematical safety
    q_fit = np.clip(q_fit, np.maximum(q - hard_q, 1.0 / 80.0), q + hard_q)
    z_out = np.where(valid, 1.0 / np.maximum(q_fit, 1e-5), z)
    return z_out.astype(np.float32)


class GhostZeroDepthFilter:
    """Stateful real-time zero-weight robotics depth perception filter.

    Drop-in compatible with Intel RealSense, OAK-D, ROS 2 sensor_msgs/Image depth frames,
    and KITTI / Ouster / Livox range images.
    """

    def __init__(
        self,
        em_wltr_radius: int = 2,
        metric_cutoff_m: float = 0.50,
        temporal_alpha: float = 0.35,
        pulse_cap: float = 1.000,
    ) -> None:
        self.em_wltr_radius = int(em_wltr_radius)
        self.metric_cutoff_m = float(metric_cutoff_m)
        self.temporal_alpha = float(temporal_alpha)
        self.pulse_cap = float(pulse_cap)
        self._prev_depth: Optional[np.ndarray] = None
        self._prev_pose: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._prev_depth = None
        self._prev_pose = None

    def _se3_warp_prev(
        self,
        prev_z: np.ndarray,
        T_prev: np.ndarray,
        T_curr: np.ndarray,
        K: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Forward-splat previous frame into current camera frame using SE(3) ego pose."""
        h, w = prev_z.shape
        rays_p = _camera_rays_world(h, w, K, R_world_cam=None)
        pts_p = rays_p * prev_z[..., None]
        T_rel = np.linalg.inv(T_curr) @ T_prev
        R_rel = T_rel[:3, :3]
        t_rel = T_rel[:3, 3]
        pts_c = np.einsum("ij,hwj->hwi", R_rel, pts_p) + t_rel[None, None, :]
        zc = pts_c[..., 2]
        valid = (prev_z > 0.2) & (zc > 0.2)
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        uc = np.rint(cx + fx * (pts_c[..., 0] / np.maximum(zc, 1e-4))).astype(np.int32)
        vc = np.rint(cy - fy * (pts_c[..., 1] / np.maximum(zc, 1e-4))).astype(np.int32)
        in_b = valid & (uc >= 0) & (uc < w) & (vc >= 0) & (vc < h)

        warped = np.full((h, w), np.inf, dtype=np.float32)
        ys = vc[in_b]
        xs = uc[in_b]
        zs = zc[in_b].astype(np.float32)
        # Keep closest depth (exact occlusion ordering)
        np.minimum.at(warped, (ys, xs), zs)
        has_w = np.isfinite(warped)
        warped = np.where(has_w, warped, 0.0)
        return warped, has_w

    def process_frame(
        self,
        depth_m: np.ndarray,
        intensity: Optional[np.ndarray] = None,
        pose_4x4: Optional[np.ndarray] = None,
        K: Optional[np.ndarray] = None,
        radar_uvz: Optional[np.ndarray] = None,
    ) -> GhostZeroResult:
        z_raw = np.asarray(depth_m, dtype=np.float32)
        h, w = z_raw.shape
        if K is None:
            K = _default_intrinsics(h, w)
        R_wc = None if pose_4x4 is None else np.asarray(pose_4x4[:3, :3], dtype=np.float64)
        t_wc = None if pose_4x4 is None else np.asarray(pose_4x4[:3, 3], dtype=np.float64)

        # Law 6: 0D Radiometric-Topological Rain / Fog Backscatter De-Scattering
        z_norain, rain_mask = pierce_atmospheric_rain(z_raw, intensity=intensity)

        # Law 1: Radiometric-First Ghost Detection & Projective 1/z Unfolding
        y_ground = estimate_imu_ground_plane(z_norain, K, R_wc, t_wc)
        z_unfold, ghost_mask = detect_and_unfold_multipath_ghosts(
            z_norain, intensity=intensity, K=K, R_world_cam=R_wc, cam_pos_world=t_wc, y_ground=y_ground
        )

        # Law 7: Sparse 4D mmWave Radar Projective 1/z Frameless-Glass Unfolding (optional)
        if radar_uvz is not None:
            z_unfold, fglass_mask = unfold_frameless_glass_radar(
                z_unfold, intensity=intensity, radar_uvz=radar_uvz, exclude_mask=ghost_mask
            )
            ghost_mask |= fglass_mask

        # Law 2: 1D-Pole-Safe Straddle Flying-Pixel Gate
        z_gate, flying_mask = straddle_flying_pixel_gate(z_unfold, ghost_mask=ghost_mask)

        # Optional SE(3) Ego-Motion Temporal Fusion (rejecting disocclusion / dynamic wakes)
        disocc_mask = np.zeros((h, w), dtype=bool)
        if self._prev_depth is not None and self._prev_depth.shape == z_gate.shape:
            if pose_4x4 is not None and self._prev_pose is not None:
                z_pred, has_pred = self._se3_warp_prev(self._prev_depth, self._prev_pose, pose_4x4, K)
            else:
                z_pred, has_pred = self._prev_depth, (self._prev_depth > 0.15)
            dz = np.abs(z_gate - z_pred)
            agree = has_pred & (dz < (0.18 + 0.04 * z_gate)) & (~ghost_mask)
            disocc_mask = (~has_pred) | (dz >= (0.35 + 0.06 * z_gate))
            z_fused = np.where(agree, (1.0 - self.temporal_alpha) * z_pred + self.temporal_alpha * z_gate, z_gate)
        else:
            z_fused = z_gate

        # Law 3: Projective Inverse-Depth Local Tangent Regression (EM-WLTR)
        z_clean = em_wltr_inverse_depth(
            z_fused, radius=self.em_wltr_radius, metric_cutoff_m=self.metric_cutoff_m
        )

        # Law 4: Active Solid-State LiDAR Next-Frame Beam Allocation (strict <= pulse_cap budget)
        gx = np.abs(np.diff(z_clean, axis=1, prepend=z_clean[:, :1]))
        gy = np.abs(np.diff(z_clean, axis=0, prepend=z_clean[:1, :]))
        edge_score = np.clip((gx + gy) / np.maximum(0.08 * z_clean, 0.12), 0.0, 1.0)
        raw_priority = (
            0.30
            + 0.90 * ghost_mask.astype(np.float32)
            + 0.70 * flying_mask.astype(np.float32)
            + 0.85 * disocc_mask.astype(np.float32)
            + 0.55 * edge_score.astype(np.float32)
        )
        mean_p = float(np.mean(raw_priority))
        scale = min(1.0, self.pulse_cap / max(mean_p, 1e-6))
        beam_priority = (raw_priority * scale).astype(np.float32)

        self._prev_depth = z_clean.copy()
        self._prev_pose = None if pose_4x4 is None else np.asarray(pose_4x4, dtype=np.float64).copy()

        telemetry = {
            "y_ground_m": float(y_ground),
            "ghost_fraction": float(np.mean(ghost_mask)),
            "rain_fraction": float(np.mean(rain_mask)),
            "flying_fraction": float(np.mean(flying_mask)),
            "mean_pulse_budget": float(np.mean(beam_priority)),
            "neural_weights_mb": 0.0,
        }
        return GhostZeroResult(
            depth_m=z_clean,
            ghost_mask=ghost_mask,
            flying_mask=flying_mask,
            beam_priority=beam_priority,
            telemetry=telemetry,
        )
