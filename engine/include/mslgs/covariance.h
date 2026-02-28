/**
 * @file covariance.h
 * @brief 3DGS 协方差矩阵数学核心
 *
 * 此文件实现了从四元数旋转 + 对数缩放到 3D 协方差矩阵上三角的完整计算链。
 * 数学公式严格对齐 Metal-GS/csrc/kernels/preprocess.metal 和
 * Metal-GS/minGS/gs/helpers/transforms.py，保证浮点精度内的位级一致。
 *
 * ===== 数学公式 =====
 *
 *   给定四元数 q = (w, x, y, z)（PLY 中 rot_0=w, rot_1=x, rot_2=y, rot_3=z）
 *   给定对数缩放 log_s = (log_s0, log_s1, log_s2)（PLY 中存储的是 log-space）
 *
 *   Step 1: 归一化四元数
 *     q̂ = q / ‖q‖
 *
 *   Step 2: 四元数 → 旋转矩阵 R (3×3, row-major)
 *     标准公式，见 quat_to_rotmat()
 *
 *   Step 3: 缩放激活
 *     s = exp(log_s)
 *
 *   Step 4: M = R · diag(s)     （对 R 的每列乘以对应的缩放因子）
 *
 *   Step 5: Σ = M · M^T          （3×3 对称正定矩阵）
 *
 *   Step 6: 提取上三角 6 元素
 *     [Σ00, Σ01, Σ02, Σ11, Σ12, Σ22]
 *     → cov3d_col1 = [Σ00, Σ01, Σ02]
 *     → cov3d_col2 = [Σ11, Σ12, Σ22]
 *
 * ===== 与 Metal-GS 的对齐验证 =====
 *
 *   本实现与 Metal-GS preprocess.metal 中的 compute_cov3d() 在数学上完全等价：
 *   - Metal 使用的是 column-major float3x3（M[col][row]），
 *     本实现使用 row-major float[3][3]（R[row][col]），
 *     但最终的 Σ_{ij} 公式完全相同。
 *   - Metal 中的 AccumType 默认为 float（非 M4 bfloat 模式），
 *     本实现全部使用 float 精度。
 */

#ifndef MSLGS_COVARIANCE_H
#define MSLGS_COVARIANCE_H

#include <cmath>
#include <cstring>
#include <algorithm>

namespace mslgs {

// ============================================================================
// sigmoid 激活函数（用于 opacity 激活）
// ============================================================================

/**
 * @brief 标准 sigmoid 函数: σ(x) = 1 / (1 + exp(-x))
 */
inline float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

// ============================================================================
// 四元数 → 3×3 旋转矩阵
// ============================================================================

/**
 * @brief 将归一化四元数转换为 3×3 旋转矩阵（row-major）
 *
 * 输入四元数格式: (w, x, y, z)
 *   - w = rot_0 (标量部分)
 *   - x = rot_1, y = rot_2, z = rot_3 (向量部分)
 *
 * 输入四元数会先进行归一化（容忍非单位四元数输入）。
 *
 * 输出旋转矩阵 R_out[3][3] 采用 row-major 存储:
 *   R_out[i][j] = R_{ij}
 *
 * 数学公式（标准旋转矩阵）：
 *   R = | 1-2(y²+z²)   2(xy-wz)    2(xz+wy) |
 *       | 2(xy+wz)     1-2(x²+z²)  2(yz-wx) |
 *       | 2(xz-wy)     2(yz+wx)    1-2(x²+y²)|
 *
 * 与 Metal-GS preprocess.metal::quat_to_rotmat() 完全等价。
 * Metal 使用 (x,y,z,w) 顺序但数学相同。
 *
 * @param qw, qx, qy, qz 四元数分量
 * @param R_out 输出的 3×3 旋转矩阵 (row-major)
 */
inline void quat_to_rotmat(float qw, float qx, float qy, float qz,
                           float R_out[3][3]) {
    // 归一化（rsqrt 方式，与 Metal 端一致）
    float sq_norm = qw*qw + qx*qx + qy*qy + qz*qz;
    float inv_n = 1.0f / std::sqrt(std::max(sq_norm, 1e-8f));
    float w = qw * inv_n;
    float x = qx * inv_n;
    float y = qy * inv_n;
    float z = qz * inv_n;

    // Row 0
    R_out[0][0] = 1.0f - 2.0f * (y*y + z*z);
    R_out[0][1] = 2.0f * (x*y - w*z);
    R_out[0][2] = 2.0f * (x*z + w*y);

    // Row 1
    R_out[1][0] = 2.0f * (x*y + w*z);
    R_out[1][1] = 1.0f - 2.0f * (x*x + z*z);
    R_out[1][2] = 2.0f * (y*z - w*x);

    // Row 2
    R_out[2][0] = 2.0f * (x*z - w*y);
    R_out[2][1] = 2.0f * (y*z + w*x);
    R_out[2][2] = 1.0f - 2.0f * (x*x + y*y);
}

// ============================================================================
// 协方差矩阵计算
// ============================================================================

/**
 * @brief 从旋转矩阵和活性缩放因子计算 3D 协方差矩阵上三角
 *
 * 计算公式:
 *   M = R · diag(s)        （对 R 的每列分别乘以 sx, sy, sz）
 *   Σ = M · M^T
 *
 * 其中 s 是已激活的（exp 后的）缩放因子。
 *
 * 输出 6 个上三角元素:
 *   cov_out[0] = Σ00, cov_out[1] = Σ01, cov_out[2] = Σ02
 *   cov_out[3] = Σ11, cov_out[4] = Σ12, cov_out[5] = Σ22
 *
 * 与 Metal-GS preprocess.metal::compute_cov3d() 位级对齐。
 *
 * @param R       3×3 旋转矩阵 (row-major: R[row][col])
 * @param sx, sy, sz 已激活的缩放因子（exp 后）
 * @param cov_out 输出 6 元素上三角数组
 */
inline void compute_cov3d(const float R[3][3],
                          float sx, float sy, float sz,
                          float cov_out[6]) {
    // M = R · diag(s)
    // M[i][j] = R[i][j] * s[j]
    //
    // 等价于 Metal 的: M = float3x3(R[0]*s.x, R[1]*s.y, R[2]*s.z)
    // (Metal 是 column-major，R[col] 是列向量)
    // 在 row-major 中: M[row][col] = R[row][col] * s[col]

    float M[3][3];
    for (int i = 0; i < 3; ++i) {
        M[i][0] = R[i][0] * sx;
        M[i][1] = R[i][1] * sy;
        M[i][2] = R[i][2] * sz;
    }

    // Σ = M · M^T
    // Σ[i][j] = Σ_k M[i][k] * M[j][k]
    //
    // 与 Metal 端的对应:
    //   Metal: s00 = M[0].x*M[0].x + M[1].x*M[1].x + M[2].x*M[2].x
    //   这里 Metal 的 M[col][row]，所以 M[0].x = M_{00}(row=0,col=0)
    //   即: Σ00 = M_{00}^2 + M_{01}^2 + M_{02}^2
    //        = M[0][0]^2 + M[0][1]^2 + M[0][2]^2  (row-major)
    //        = Σ_k M[0][k] * M[0][k]
    //   对齐验证通过。

    float s00 = M[0][0]*M[0][0] + M[0][1]*M[0][1] + M[0][2]*M[0][2];
    float s01 = M[0][0]*M[1][0] + M[0][1]*M[1][1] + M[0][2]*M[1][2];
    float s02 = M[0][0]*M[2][0] + M[0][1]*M[2][1] + M[0][2]*M[2][2];
    float s11 = M[1][0]*M[1][0] + M[1][1]*M[1][1] + M[1][2]*M[1][2];
    float s12 = M[1][0]*M[2][0] + M[1][1]*M[2][1] + M[1][2]*M[2][2];
    float s22 = M[2][0]*M[2][0] + M[2][1]*M[2][1] + M[2][2]*M[2][2];

    cov_out[0] = s00;
    cov_out[1] = s01;
    cov_out[2] = s02;
    cov_out[3] = s11;
    cov_out[4] = s12;
    cov_out[5] = s22;
}

// ============================================================================
// 一体化便捷函数：四元数 + 对数缩放 → 协方差上三角
// ============================================================================

/**
 * @brief 从四元数和对数缩放直接计算协方差矩阵上三角
 *
 * 内部先做 exp(log_scale) 激活，再调用 quat_to_rotmat → compute_cov3d。
 *
 * @param qw, qx, qy, qz PLY 中的四元数 (rot_0=w, rot_1=x, rot_2=y, rot_3=z)
 * @param log_sx, log_sy, log_sz PLY 中的对数缩放 (scale_0, scale_1, scale_2)
 * @param cov_out 输出 6 元素上三角
 */
inline void quat_scale_to_cov3d(float qw, float qx, float qy, float qz,
                                float log_sx, float log_sy, float log_sz,
                                float cov_out[6]) {
    // Step 1: 旋转矩阵
    float R[3][3];
    quat_to_rotmat(qw, qx, qy, qz, R);

    // Step 2: 缩放激活（PLY 存储的是 log-space）
    float sx = std::exp(log_sx);
    float sy = std::exp(log_sy);
    float sz = std::exp(log_sz);

    // Step 3: 协方差计算
    compute_cov3d(R, sx, sy, sz, cov_out);
}

// ============================================================================
// SH DC → base_color 转换
// ============================================================================

/// 球谐函数 0 阶系数: C0 = 1 / (2 * sqrt(π))
constexpr float SH_C0 = 0.28209479177387814f;

/**
 * @brief 将 SH DC 系数转换为初始 base_color
 *
 * 公式: color = SH_C0 * f_dc + 0.5
 * 这是在无高阶 SH 贡献时的视角无关基色。
 *
 * @param f_dc_r, f_dc_g, f_dc_b SH DC 系数
 * @param color_out 输出 RGB 颜色 [3]
 */
inline void sh_dc_to_base_color(float f_dc_r, float f_dc_g, float f_dc_b,
                                float color_out[3]) {
    color_out[0] = SH_C0 * f_dc_r + 0.5f;
    color_out[1] = SH_C0 * f_dc_g + 0.5f;
    color_out[2] = SH_C0 * f_dc_b + 0.5f;
}

}  // namespace mslgs

#endif  // MSLGS_COVARIANCE_H
