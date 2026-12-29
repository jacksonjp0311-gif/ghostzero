// ============================================================================
// GhostZero v1.0.0 - Drop-In DirectX 12 / Isaac Sim / Unreal / Unity HLSL SM6
// Law 2: 1D-Pole-Safe Macro-Edge Convex-Straddle Flying-Pixel Gate
// Law 3: Projective Inverse-Depth Local Tangent Regression (EM-WLTR in q=1/z)
// Zero neural weights. Vendor-free (AMD / NVIDIA / Intel / ARM / Jetson).
// ============================================================================

cbuffer GhostZeroCB : register(b0) {
    uint  g_width;
    uint  g_height;
    uint  g_stride;
    float g_sigma_m;   // default 0.24m
    float g_hard_m;    // default 0.50m
    float g_ridge;     // default 0.01
    float g_edge_jump; // default 0.95m
    float g_pad;
};

StructuredBuffer<float4>   t_depth_in  : register(t0); // .x = depth_m
RWStructuredBuffer<float4> u_depth_out : register(u0);

float2 gz_solve_3x3_a0(float a00, float a01, float a02, float a11, float a12, float a22, float b0, float b1, float b2) {
    float det = a00 * (a11 * a22 - a12 * a12) - a01 * (a01 * a22 - a12 * a02) + a02 * (a01 * a12 - a11 * a02);
    if (abs(det) < 1e-8) return float2(b0 / max(1e-8, a00), 0.0);
    float num0 = b0 * (a11 * a22 - a12 * a12) - a01 * (b1 * a22 - a12 * b2) + a02 * (b1 * a12 - a11 * b2);
    return float2(num0 / det, 1.0);
}

[numthreads(8, 8, 1)]
void CS_GhostZero_StraddleGate(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= g_width || gid.y >= g_height) return;
    uint idx = gid.y * g_width + gid.x;
    float4 src = t_depth_in[idx];
    float zc = src.x;
    if (zc <= 0.0 || gid.x == 0u || gid.x + 1u >= g_width || gid.y == 0u || gid.y + 1u >= g_height) {
        u_depth_out[idx] = src;
        return;
    }

    float zu = t_depth_in[(gid.y - 1u) * g_width + gid.x].x;
    float zd = t_depth_in[(gid.y + 1u) * g_width + gid.x].x;
    bool vert_sup = (zu > 0.0 && abs(zu - zc) < 0.55) || (zd > 0.0 && abs(zd - zc) < 0.55);

    float z_min = 999.0, z_max = -1.0;
    uint agree = 0u, fg_sup = 0u;
    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            if (dy == 0 && dx == 0) continue;
            float zn = t_depth_in[uint(int(gid.y) + dy) * g_width + uint(int(gid.x) + dx)].x;
            if (zn <= 0.0) continue;
            z_min = min(z_min, zn);
            z_max = max(z_max, zn);
            if (abs(zn - zc) < 0.30) agree++;
        }
    }
    [unroll]
    for (int dy2 = -1; dy2 <= 1; ++dy2) {
        [unroll]
        for (int dx2 = -1; dx2 <= 1; ++dx2) {
            float zn = t_depth_in[uint(int(gid.y) + dy2) * g_width + uint(int(gid.x) + dx2)].x;
            if (zn > 0.0 && abs(zn - z_min) < 0.28) fg_sup++;
        }
    }

    // Macro-edge interior straddle flying pixel -> conservative snap to foreground z_min!
    if ((z_max - z_min > g_edge_jump) && (fg_sup >= 2u) && (zc > z_min + 0.30) && (zc < z_max - 0.30) && agree <= 1u) {
        zc = z_min;
    } else if (agree <= 1u && !(vert_sup && zc < z_max - 0.50)) {
        // 0D isolated road/wall spike -> snap to local interior neighbor average
        float s = 0.0; uint c = 0u;
        [unroll]
        for (int dy3 = -1; dy3 <= 1; ++dy3) {
            [unroll]
            for (int dx3 = -1; dx3 <= 1; ++dx3) {
                if (dy3 == 0 && dx3 == 0) continue;
                float zn = t_depth_in[uint(int(gid.y) + dy3) * g_width + uint(int(gid.x) + dx3)].x;
                if (zn > 0.0) { s += zn; c++; }
            }
        }
        if (c > 0u) zc = s / float(c);
    }
    u_depth_out[idx] = float4(zc, src.yzw);
}

[numthreads(8, 8, 1)]
void CS_GhostZero_EM_WLTR(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= g_width || gid.y >= g_height) return;
    uint idx = gid.y * g_width + gid.x;
    float4 src = t_depth_in[idx];
    float zc = max(0.15, src.x);
    float qc = 1.0 / zc;
    float sig_q = g_sigma_m / (zc * zc);
    float hard_q = g_hard_m / (zc * zc);
    float inv_sig2 = 1.0 / max(1e-10, sig_q * sig_q);
    int st = int(max(1u, g_stride));

    float a00 = 0.0, a01 = 0.0, a02 = 0.0, a11 = 0.0, a12 = 0.0, a22 = 0.0;
    float b0 = 0.0, b1 = 0.0, b2 = 0.0;
    uint cnt = 0u;

    for (int dy = -2; dy <= 2; ++dy) {
        int yy = clamp(int(gid.y) + dy * st, 0, int(g_height) - 1);
        float fy = float(dy);
        for (int dx = -2; dx <= 2; ++dx) {
            int xx = clamp(int(gid.x) + dx * st, 0, int(g_width) - 1);
            float zn = max(0.15, t_depth_in[uint(yy) * g_width + uint(xx)].x);
            float qn = 1.0 / zn;
            float dq = abs(qn - qc);
            if (dq > hard_q) continue;
            float fx = float(dx);
            float w = exp(-(fx * fx + fy * fy) * (1.0 / 5.5) - dq * dq * inv_sig2);
            a00 += w; a01 += w * fx; a02 += w * fy;
            a11 += w * fx * fx; a12 += w * fx * fy; a22 += w * fy * fy;
            b0 += w * qn; b1 += w * fx * qn; b2 += w * fy * qn;
            cnt++;
        }
    }

    float final_z = zc;
    if (cnt >= 5u) {
        float2 sol = gz_solve_3x3_a0(a00, a01, a02, a11 + g_ridge, a12, a22 + g_ridge, b0, b1, b2);
        final_z = (sol.y > 0.5 && sol.x > 0.03 && abs(sol.x - qc) < hard_q)
            ? (1.0 / sol.x) : (1.0 / max(0.03, b0 / max(1e-8, a00)));
    } else if (a00 > 1e-6) {
        final_z = 1.0 / max(0.03, b0 / max(1e-8, a00));
    }
    u_depth_out[idx] = float4(final_z, src.yzw);
}
