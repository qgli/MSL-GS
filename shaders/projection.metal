/**
 * @file shaders/projection.metal
 * @brief GPU 投影 Compute Shader — 3D→2D EWA Splatting + Tile Binning
 *
 * ===== 数学公式 =====
 *
 *   给定 3D 高斯中心 p ∈ ℝ³, 协方差 Σ₃D (上三角 6 元素),
 *   视图矩阵 W (row-major 4×4), 焦距 (fx, fy):
 *
 *   Step 1: 世界坐标 → 相机坐标
 *     p_cam = W · [p, 1]ᵀ ,  z = p_cam.z
 *
 *   Step 2: FOV 保护带裁剪
 *     lim_x = 1.3 · tan_fovx,  lim_y = 1.3 · tan_fovy
 *     tx = clamp(p_cam.x/z, -lim_x, lim_x)
 *     ty = clamp(p_cam.y/z, -lim_y, lim_y)
 *
 *   Step 3: Jacobian (2×3 嵌入 3×3)
 *     J = | fx/z    0      -fx·tx/z  |
 *         | 0       fy/z   -fy·ty/z  |
 *         | 0       0       0        |
 *     (MSL column-major: J[col][row])
 *
 *   Step 4: W 提取 (视图矩阵旋转部分, transposed for column-major)
 *     W3 = float3x3( W.col0.xyz, W.col1.xyz, W.col2.xyz )  // row-major→column-major
 *
 *   Step 5: T = J · W3
 *
 *   Step 6: EWA Splatting
 *     Σ'₂D = (T · Σ₃D · Tᵀ)[0:2, 0:2] + blur·I
 *     其中 blur = 0.3 (AA_BLUR)
 *
 *   Step 7: Conic (逆协方差 2D)
 *     cov2d = (a, b, c),  det = a·c - b²
 *     conic = (c/det, -b/det, a/det)
 *
 *   Step 8: 特征值半径
 *     half_trace = 0.5·(a + c)
 *     disc = max(0.1, half_trace² - det)
 *     radius = ceil(3 · sqrt(half_trace + sqrt(disc)))
 *
 *   Step 9: 屏幕投影
 *     u = fx · p_cam.x / z + principal_x
 *     v = fy · p_cam.y / z + principal_y
 *
 *   Step 10: Tile Binning
 *     对覆盖的每个 tile, atomic_fetch_add(tile_counts, 1)
 */

#include "common.h"

// ============================================================================
// 常量
// ============================================================================

constant float AA_BLUR     = 0.3f;
constant float CLIP_NEAR   = 0.01f;
constant float GUARD_BAND  = 1.3f;


// ============================================================================
// 辅助: 从上三角 6 元素重建对称 3×3 矩阵
// ============================================================================

inline float3x3 symmetric_from_upper_tri(float3 col1, float3 col2) {
    // col1 = (Σ00, Σ01, Σ02)
    // col2 = (Σ11, Σ12, Σ22)
    return float3x3(
        float3(col1.x, col1.y, col1.z),   // column 0: (Σ00, Σ01, Σ02)
        float3(col1.y, col2.x, col2.y),   // column 1: (Σ01, Σ11, Σ12)
        float3(col1.z, col2.y, col2.z)    // column 2: (Σ02, Σ12, Σ22)
    );
}


// ============================================================================
// row-major 4×4 矩阵 · 齐次坐标变换
// ============================================================================

inline float3 transform_point_row_major(constant float4x4& M, float3 p) {
    // M 在 Metal 中是 column-major float4x4
    // 但 ProjectionParams 中的 view_matrix 是 CPU 按 row-major 写入的
    // Metal 的 float4x4 以 column-major 存储
    // CPU row-major [r0c0, r0c1, r0c2, r0c3, r1c0, ...] 
    // 映射到 Metal 的 M[col][row]
    // 所以 M[0] = column0 = (r0c0, r1c0, r2c0, r3c0)
    // M · p (column-major) = 转置(row-major) · p = p · row-major
    // 实际上 Metal's M * float4(p,1) 做的是 column-major multiply
    // 如果 CPU 以 row-major 传入，Metal 会将其读取为转置
    // 因此: result = transpose(M) * float4(p, 1)
    // 或等价地: result = float4(p, 1) * M (行向量乘)
    float4 hp = float4(p, 1.0f);
    float4 r;
    r.x = dot(hp, M[0]);
    r.y = dot(hp, M[1]);
    r.z = dot(hp, M[2]);
    return r.xyz;
}

// ============================================================================
// 核心 Kernel: projection_and_binning
// ============================================================================

kernel void projection_and_binning(
    device const uint8_t*    payloads       [[buffer(0)]],  // HotPayload 数组 (stride=128)
    constant ProjectionParams& params       [[buffer(1)]],
    device const uint*       active_indices [[buffer(2)]],
    device atomic_uint*      tile_counts    [[buffer(3)]],
    device uint8_t*          payloads_out   [[buffer(4)]],  // 输出 (same buffer, writable alias)
    uint                     tid            [[thread_position_in_grid]]
) {
    if (tid >= params.num_gaussians) return;

    uint idx = active_indices[tid];

    // ── 读取 HotPayload (stride=128) ──
    device const uint8_t* base = payloads + idx * HOT_PAYLOAD_STRIDE;
    device const float* pos_ptr    = (device const float*)(base +  0);
    device const float* col1_ptr   = (device const float*)(base + 16);
    device const float* col2_ptr   = (device const float*)(base + 28);

    float3 position = float3(pos_ptr[0], pos_ptr[1], pos_ptr[2]);
    float3 cov3d_c1 = float3(col1_ptr[0], col1_ptr[1], col1_ptr[2]);
    float3 cov3d_c2 = float3(col2_ptr[0], col2_ptr[1], col2_ptr[2]);

    // ── Step 1: 世界坐标 → 相机坐标 ──
    // view_matrix 从 CPU row-major 传入 → Metal column-major 存储
    // 需要 transpose 语义
    float4 hp = float4(position, 1.0f);
    float3 p_cam;
    // CPU row-major: view_matrix[row][col]
    // Metal: view_matrix[col][row]
    // p_cam = view_matrix_rowmajor * hp
    // = (hp^T * view_matrix_colmajor)^T ... nah simpler:
    // Metal stores col-major. CPU wrote row-major. So Metal's M is transpose of intended.  
    // To get p_cam = V_rowmajor * hp, we do: hp * V_colmajor (since V_colmajor = V_rowmajor^T)
    // But float4x4 * float4 in MSL is col-major multiply. We want (V_rowmajor^T)^T * hp = V_rowmajor * hp
    // Since Metal has V_rowmajor^T stored as M: we want transpose(M) * hp.
    // transpose(M) * hp = hp^T * M = dot products with columns
    p_cam.x = dot(hp, params.view_matrix[0]);
    p_cam.y = dot(hp, params.view_matrix[1]);
    p_cam.z = dot(hp, params.view_matrix[2]);

    float z = p_cam.z;

    // ── 近平面剔除 ──
    if (z < CLIP_NEAR) return;

    float rz  = 1.0f / z;
    float rz2 = rz * rz;

    // ── Step 2: FOV 保护带 ──
    float lim_x = GUARD_BAND * params.tan_fovx;
    float lim_y = GUARD_BAND * params.tan_fovy;
    float tx = clamp(p_cam.x * rz, -lim_x, lim_x);
    float ty = clamp(p_cam.y * rz, -lim_y, lim_y);

    // ── Step 3: Jacobian J (column-major 3×3) ──
    float fx = params.focal_x;
    float fy = params.focal_y;

    float3x3 J = float3x3(
        float3(fx * rz,    0.0f,     0.0f),         // col 0
        float3(0.0f,       fy * rz,  0.0f),         // col 1
        float3(-fx * tx * rz, -fy * ty * rz, 0.0f)  // col 2
    );

    // ── Step 4: W (视图矩阵旋转部分, column-major) ──
    // Metal view_matrix 是 CPU row-major 的转置
    // CPU row-major: R[row][col], 旋转部分 = rows 0-2, cols 0-2
    // Metal: M[col][row], 所以 M[c].xyz = (R[0][c], R[1][c], R[2][c]) = column c of rotation
    // 但我们需要 column-major W 代表 row-major rotation:
    // W_colmajor[c] = (R[c][0], R[c][1], R[c][2]) = row c of R
    // = Metal M transposed: M[0..2][c]
    // Actually, since Metal's M stores transpose of row-major:
    // M[col][row] = R_rowmajor[row][col]   wait no.
    // CPU writes flat array [r0c0, r0c1, r0c2, r0c3, r1c0, ...] into float4x4.
    // Metal's float4x4 columns[4]: the first 4 floats go into columns[0].
    // So columns[0] = float4(r0c0, r0c1, r0c2, r0c3)
    // columns[1] = float4(r1c0, r1c1, r1c2, r1c3)
    // This means M[0] = first row of row-major! That's row0 as a column.
    // So M[col_idx] = row[col_idx] of the original row-major matrix.
    // Therefore M is effectively the transpose!
    //
    // For the 3x3 rotation part W (column-major representation of the 3x3 rotation):
    // We want W to represent the 3x3 rotation R such that:
    // T = J * W represents Jacobian * rotation
    //
    // Metal-GS does:
    //   float3x3 W = float3x3(
    //     float3(viewmat[0], viewmat[4], viewmat[8]),
    //     float3(viewmat[1], viewmat[5], viewmat[9]),
    //     float3(viewmat[2], viewmat[6], viewmat[10])
    //   );
    // which for flat row-major viewmat gives columns of W as:
    //   col0 = (v[0], v[4], v[8]) = (R00, R10, R20) = column 0 of rotation
    //   col1 = (v[1], v[5], v[9]) = (R01, R11, R21) = column 1 of rotation
    //   col2 = (v[2], v[6], v[10]) = (R02, R12, R22) = column 2 of rotation
    // This is correct column-major representation.
    //
    // In our case, Metal's params.view_matrix[row_idx] = row[row_idx]:
    //   M[0] = (R00, R01, R02, T0)  -- row 0
    //   M[1] = (R10, R11, R12, T1)  -- row 1
    //   M[2] = (R20, R21, R22, T2)  -- row 2
    // We need W with columns = columns of R:
    //   col0 = (R00, R10, R20) = (M[0].x, M[1].x, M[2].x)
    //   col1 = (R01, R11, R21) = (M[0].y, M[1].y, M[2].y)
    //   col2 = (R02, R12, R22) = (M[0].z, M[1].z, M[2].z)

    float3 row0 = params.view_matrix[0].xyz;
    float3 row1 = params.view_matrix[1].xyz;
    float3 row2 = params.view_matrix[2].xyz;

    float3x3 W = float3x3(
        float3(row0.x, row1.x, row2.x),   // col 0 of rotation
        float3(row0.y, row1.y, row2.y),   // col 1 of rotation
        float3(row0.z, row1.z, row2.z)    // col 2 of rotation
    );

    // ── Step 5: T = J · W ──
    float3x3 T = J * W;

    // ── Step 6: EWA Splatting: Σ'₂D = T · Σ₃D · Tᵀ + blur·I ──
    float3x3 V = symmetric_from_upper_tri(cov3d_c1, cov3d_c2);
    float3x3 cov_full = T * V * transpose(T);

    float a = cov_full[0][0] + AA_BLUR;
    float b = cov_full[0][1];
    float c = cov_full[1][1] + AA_BLUR;

    // ── Step 7: Conic (逆 2D 协方差) ──
    float det = a * c - b * b;
    if (det <= 0.0f) return;  // 退化椭圆

    float inv_det = 1.0f / det;
    float3 conic = float3(c * inv_det, -b * inv_det, a * inv_det);

    // ── Step 8: 特征值半径 ──
    float half_trace = 0.5f * (a + c);
    float disc = max(0.1f, half_trace * half_trace - det);
    float lambda_max = half_trace + sqrt(disc);
    float pixel_radius = ceil(3.0f * sqrt(lambda_max));

    if (pixel_radius <= 0.0f) return;

    // ── Step 9: 屏幕投影坐标 ──
    float u = fx * p_cam.x * rz + params.principal_x;
    float v = fy * p_cam.y * rz + params.principal_y;

    // ── 写回 HotPayload (GPU 写区) ──
    device uint8_t* out_base = payloads_out + idx * HOT_PAYLOAD_STRIDE;
    device float* conic_ptr  = (device float*)(out_base + 52);
    device float* mean2d_ptr = (device float*)(out_base + 64);
    device float* rad_ptr    = (device float*)(out_base + 72);
    device float* depth_ptr  = (device float*)(out_base + 76);

    conic_ptr[0]  = conic.x;
    conic_ptr[1]  = conic.y;
    conic_ptr[2]  = conic.z;
    mean2d_ptr[0] = u;
    mean2d_ptr[1] = v;
    *rad_ptr      = pixel_radius;
    *depth_ptr    = z;

    // ── Step 10: Tile Binning (原子累加) ──
    float tile_sz = float(params.tile_size);
    int tile_min_x = max(0, int(floor((u - pixel_radius) / tile_sz)));
    int tile_min_y = max(0, int(floor((v - pixel_radius) / tile_sz)));
    int tile_max_x = min(int(params.num_tiles_x) - 1,
                         int(floor((u + pixel_radius) / tile_sz)));
    int tile_max_y = min(int(params.num_tiles_y) - 1,
                         int(floor((v + pixel_radius) / tile_sz)));

    for (int ty = tile_min_y; ty <= tile_max_y; ++ty) {
        for (int tx2 = tile_min_x; tx2 <= tile_max_x; ++tx2) {
            uint tile_id = uint(ty) * params.num_tiles_x + uint(tx2);
            atomic_fetch_add_explicit(&tile_counts[tile_id],
                                      1u,
                                      memory_order_relaxed);
        }
    }
}
