/**
 * @file sh_eval.h
 * @brief CPU 侧球谐函数 (SH) 颜色预计算
 *
 * 此文件实现了 3DGS 标准球谐函数 (Degree 0-3) 在 CPU 端的高速求值。
 * 数学公式严格对齐 Metal-GS/csrc/kernels/sh_forward.metal。
 *
 * ===== SH 系数内存布局 =====
 *
 *   PLY 文件中:
 *     f_dc_0, f_dc_1, f_dc_2         → DC (Basis 0) 的 R, G, B
 *     f_rest_0, f_rest_1, ..., f_rest_44  → 高阶系数
 *
 *   f_rest 的展平方式: shape [15, 3] → [45]
 *     f_rest[k] 对应：
 *       basis = k / 3  (0-14, 对应 SH 基底 1-15)
 *       channel = k % 3 (0=R, 1=G, 2=B)
 *
 *   所以: sh_rest = [B1_R, B1_G, B1_B, B2_R, B2_G, B2_B, ..., B15_R, B15_G, B15_B]
 *
 * ===== SH 基底函数 =====
 *
 *   给定单位视线方向 d̂ = (x, y, z):
 *
 *   Degree 0 (1 basis):
 *     Y0 = C0
 *
 *   Degree 1 (3 bases):
 *     Y1 = -C1 * y,  Y2 = C1 * z,  Y3 = -C1 * x
 *
 *   Degree 2 (5 bases):
 *     Y4  = C2_0 * xy
 *     Y5  = C2_1 * yz
 *     Y6  = C2_2 * (2z² - x² - y²)
 *     Y7  = C2_3 * xz
 *     Y8  = C2_4 * (x² - y²)
 *
 *   Degree 3 (7 bases):
 *     Y9  = C3_0 * y(3x² - y²)
 *     Y10 = C3_1 * xyz
 *     Y11 = C3_2 * y(4z² - x² - y²)
 *     Y12 = C3_3 * z(2z² - 3x² - 3y²)
 *     Y13 = C3_4 * x(4z² - x² - y²)
 *     Y14 = C3_5 * z(x² - y²)
 *     Y15 = C3_6 * x(x² - 3y²)
 *
 * ===== NEON 优化 =====
 *
 *   SH basis 值对同一视角下的所有高斯是相同的（仅系数不同），
 *   因此预计算 16 个 basis 值，然后对每个高斯执行向量点积。
 *   使用 NEON vld1q_f32 + vfmaq_f32 实现 4-wide FMA 累加。
 */

#ifndef MSLGS_SH_EVAL_H
#define MSLGS_SH_EVAL_H

#include "types.h"
#include <cstdint>
#include <cstddef>
#include <vector>

namespace mslgs {

// ============================================================================
// SH 常量
// ============================================================================

// Degree 0
constexpr float MSLGS_SH_C0 = 0.28209479177387814f;

// Degree 1
constexpr float MSLGS_SH_C1 = 0.4886025119029199f;

// Degree 2
constexpr float MSLGS_SH_C2_0 =  1.0925484305920792f;
constexpr float MSLGS_SH_C2_1 = -1.0925484305920792f;
constexpr float MSLGS_SH_C2_2 =  0.31539156525252005f;
constexpr float MSLGS_SH_C2_3 = -1.0925484305920792f;
constexpr float MSLGS_SH_C2_4 =  0.5462742152960396f;

// Degree 3
constexpr float MSLGS_SH_C3_0 = -0.5900435899266435f;
constexpr float MSLGS_SH_C3_1 =  2.890611442640554f;
constexpr float MSLGS_SH_C3_2 = -0.4570457994644658f;
constexpr float MSLGS_SH_C3_3 =  0.3731763325901154f;
constexpr float MSLGS_SH_C3_4 = -0.4570457994644658f;
constexpr float MSLGS_SH_C3_5 =  1.445305721320277f;
constexpr float MSLGS_SH_C3_6 = -0.5900435899266435f;

// ============================================================================
// SH 基底求值 (对给定方向，预计算 16 个 Y_k 值)
// ============================================================================

/**
 * @brief 计算 16 个 SH 基底函数值
 *
 * @param dir_x, dir_y, dir_z 单位视线方向 (高斯位置 - 相机位置, 归一化)
 * @param degree SH 阶数 (0-3)
 * @param basis_out 输出 16 个 float (未使用的高阶值设为 0)
 */
inline void eval_sh_basis(float dir_x, float dir_y, float dir_z,
                          int degree, float basis_out[16]) {
    // 清零
    for (int i = 0; i < 16; ++i) basis_out[i] = 0.0f;

    float x = dir_x, y = dir_y, z = dir_z;

    // Degree 0 — 始终计算
    basis_out[0] = MSLGS_SH_C0;

    if (degree < 1) return;

    // Degree 1
    basis_out[1] = -MSLGS_SH_C1 * y;
    basis_out[2] =  MSLGS_SH_C1 * z;
    basis_out[3] = -MSLGS_SH_C1 * x;

    if (degree < 2) return;

    // Degree 2
    float xx = x * x, yy = y * y, zz = z * z;
    float xy = x * y, yz = y * z, xz = x * z;

    basis_out[4] = MSLGS_SH_C2_0 * xy;
    basis_out[5] = MSLGS_SH_C2_1 * yz;
    basis_out[6] = MSLGS_SH_C2_2 * (2.0f * zz - xx - yy);
    basis_out[7] = MSLGS_SH_C2_3 * xz;
    basis_out[8] = MSLGS_SH_C2_4 * (xx - yy);

    if (degree < 3) return;

    // Degree 3
    basis_out[9]  = MSLGS_SH_C3_0 * y * (3.0f * xx - yy);
    basis_out[10] = MSLGS_SH_C3_1 * xy * z;
    basis_out[11] = MSLGS_SH_C3_2 * y * (4.0f * zz - xx - yy);
    basis_out[12] = MSLGS_SH_C3_3 * z * (2.0f * zz - 3.0f * xx - 3.0f * yy);
    basis_out[13] = MSLGS_SH_C3_4 * x * (4.0f * zz - xx - yy);
    basis_out[14] = MSLGS_SH_C3_5 * z * (xx - yy);
    basis_out[15] = MSLGS_SH_C3_6 * x * (xx - 3.0f * yy);
}

// ============================================================================
// SH 颜色计算统计
// ============================================================================

struct SHEvalStats {
    uint32_t count;            ///< 处理的图元数
    int      degree;           ///< SH 阶数
    double   elapsed_ms;       ///< 耗时 (毫秒)
};

// ============================================================================
// 核心 SH 颜色预计算
// ============================================================================

/**
 * @brief 批量计算 SH 颜色并写入 HotPayload.base_color
 *
 * 对 active_indices 中的每个高斯:
 *   1. 计算视线方向 = normalize(position - camera_position)
 *   2. 计算 SH 基底值 Y_k (当方向对每个高斯不同时逐一计算)
 *   3. 计算颜色: color_c = Σ_k Y_k * sh_dc+rest_k_c + 0.5
 *   4. clamp 到 [0, 1]
 *   5. 写入 hot[i].base_color
 *
 * SH 系数来源:
 *   - DC (basis 0): 在 PLY 摄入时已存入 hot[i].base_color (作为临时存储，
 *     但我们这里重新计算以支持全阶 SH)
 *   - 高阶 (basis 1-15): 从 cold[i].sh_rest 读取
 *
 * 注意: hot[i].base_color 中的原始 DC-only 值会被覆写。
 *       如果 cold == nullptr 或 degree == 0，则仅计算 DC（与摄入时结果一致）。
 *
 * @param hot             HotPayload 数组 (读写: base_color 被更新)
 * @param cold            ColdPayload 数组 (只读: sh_rest)
 * @param active_indices  需要处理的图元索引
 * @param camera_pos      相机世界坐标 [3]
 * @param sh_degree       SH 阶数 (0-3)
 * @param f_dc            DC 系数数组 [N][3] (如果在 PLY 摄入时保留的话)
 *                        如果为 nullptr，使用 hot[i].base_color 中已有的 DC-only 值反推
 * @param stats           输出: 计算统计
 */
void eval_sh_colors(GaussianHotPayload* hot,
                    const GaussianColdPayload* cold,
                    const std::vector<uint32_t>& active_indices,
                    const float camera_pos[3],
                    int sh_degree,
                    const float* f_dc,  // [N * 3] or nullptr
                    SHEvalStats& stats);

/**
 * @brief 打印 SH 计算统计
 */
void print_sh_eval_stats(const SHEvalStats& stats);

}  // namespace mslgs

#endif  // MSLGS_SH_EVAL_H
