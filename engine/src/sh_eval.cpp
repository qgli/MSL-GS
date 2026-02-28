/**
 * @file sh_eval.cpp
 * @brief CPU 侧球谐函数 (SH) 颜色预计算 — 实现
 *
 * 数学公式严格对齐 Metal-GS/csrc/kernels/sh_forward.metal。
 * 使用 ARM NEON SIMD 加速点积累加（4-wide FMA）。
 *
 * SH 系数布局 (ColdPayload.sh_rest[45]):
 *   k=0..2:   Basis 1  → R, G, B
 *   k=3..5:   Basis 2  → R, G, B
 *   ...
 *   k=42..44: Basis 15 → R, G, B
 *
 * 所以 sh_rest[basis_idx * 3 + channel] 给出 (basis, channel) 的系数。
 */

#include "mslgs/sh_eval.h"
#include "mslgs/covariance.h"  // for SH_C0 (DC constant)
#include <cmath>
#include <cstdio>
#include <chrono>
#include <algorithm>

#if defined(__aarch64__) || defined(__arm64__)
#include <arm_neon.h>
#define MSLGS_HAS_NEON 1
#else
#define MSLGS_HAS_NEON 0
#endif

namespace mslgs {

// ============================================================================
// NEON 加速的 SH 点积 (16 basis × 3 channels)
// ============================================================================

#if MSLGS_HAS_NEON

/**
 * @brief 使用 NEON FMA 计算 SH 颜色 (单个高斯, 全 16 基底)
 *
 * 点积: color_c = Σ_{k=0..15} Y_k * coeff[k][c]
 *
 * 系数排列:
 *   - DC (basis 0): f_dc[0], f_dc[1], f_dc[2]
 *   - Rest (basis 1-15): sh_rest[(k-1)*3 + c]  for k=1..15
 *
 * NEON 策略: 对每个 channel，将 16 个乘积分为 4 组 × 4 个，
 * 使用 vfmaq_f32 累加。
 */
static inline void sh_dot_neon(const float basis[16],
                               const float f_dc_rgb[3],
                               const float sh_rest[45],
                               int degree,
                               float color_out[3]) {
    // 对每个 RGB channel 独立计算
    for (int c = 0; c < 3; ++c) {
        // 收集该 channel 的 16 个系数
        float coeffs[16];
        coeffs[0] = f_dc_rgb[c];

        int num_rest = 0;
        if (degree >= 1) num_rest = 3;
        if (degree >= 2) num_rest = 8;
        if (degree >= 3) num_rest = 15;

        for (int k = 0; k < num_rest; ++k) {
            coeffs[k + 1] = sh_rest[k * 3 + c];
        }
        for (int k = num_rest + 1; k < 16; ++k) {
            coeffs[k] = 0.0f;
        }

        // NEON 4-wide dot product: 4 × 4
        float32x4_t sum = vmovq_n_f32(0.0f);
        float32x4_t b0 = vld1q_f32(&basis[0]);
        float32x4_t c0 = vld1q_f32(&coeffs[0]);
        sum = vfmaq_f32(sum, b0, c0);

        float32x4_t b1 = vld1q_f32(&basis[4]);
        float32x4_t c1 = vld1q_f32(&coeffs[4]);
        sum = vfmaq_f32(sum, b1, c1);

        float32x4_t b2 = vld1q_f32(&basis[8]);
        float32x4_t c2 = vld1q_f32(&coeffs[8]);
        sum = vfmaq_f32(sum, b2, c2);

        float32x4_t b3 = vld1q_f32(&basis[12]);
        float32x4_t c3 = vld1q_f32(&coeffs[12]);
        sum = vfmaq_f32(sum, b3, c3);

        // 水平归约 (4 个 lane → 1 个标量)
        float32x2_t lo = vget_low_f32(sum);
        float32x2_t hi = vget_high_f32(sum);
        float32x2_t pair = vadd_f32(lo, hi);
        float result = vget_lane_f32(vpadd_f32(pair, pair), 0);

        // +0.5 offset + clamp [0, 1]
        result += 0.5f;
        color_out[c] = std::clamp(result, 0.0f, 1.0f);
    }
}

#else  // 标量回退

static inline void sh_dot_neon(const float basis[16],
                               const float f_dc_rgb[3],
                               const float sh_rest[45],
                               int degree,
                               float color_out[3]) {
    int num_bases = 1;
    if (degree >= 1) num_bases = 4;
    if (degree >= 2) num_bases = 9;
    if (degree >= 3) num_bases = 16;

    for (int c = 0; c < 3; ++c) {
        float sum = basis[0] * f_dc_rgb[c];
        for (int k = 1; k < num_bases; ++k) {
            sum += basis[k] * sh_rest[(k - 1) * 3 + c];
        }
        sum += 0.5f;
        color_out[c] = std::clamp(sum, 0.0f, 1.0f);
    }
}

#endif  // MSLGS_HAS_NEON

// ============================================================================
// 核心 SH 颜色预计算
// ============================================================================

void eval_sh_colors(GaussianHotPayload* hot,
                    const GaussianColdPayload* cold,
                    const std::vector<uint32_t>& active_indices,
                    const float camera_pos[3],
                    int sh_degree,
                    const float* f_dc,
                    SHEvalStats& stats) {
    auto t_start = std::chrono::high_resolution_clock::now();

    stats.count = (uint32_t)active_indices.size();
    stats.degree = sh_degree;

    // Clamp degree
    if (sh_degree < 0) sh_degree = 0;
    if (sh_degree > 3) sh_degree = 3;

    float cam_x = camera_pos[0];
    float cam_y = camera_pos[1];
    float cam_z = camera_pos[2];

    for (uint32_t idx : active_indices) {
        GaussianHotPayload& g = hot[idx];

        // --- 计算视线方向: normalize(position - camera_pos) ---
        float dx = g.position[0] - cam_x;
        float dy = g.position[1] - cam_y;
        float dz = g.position[2] - cam_z;
        float inv_len = 1.0f / std::sqrt(std::max(dx*dx + dy*dy + dz*dz, 1e-8f));
        dx *= inv_len;
        dy *= inv_len;
        dz *= inv_len;

        // --- 计算 SH 基底值 ---
        float basis[16];
        eval_sh_basis(dx, dy, dz, sh_degree, basis);

        // --- 获取 DC 系数 ---
        // 如果提供了 f_dc 数组，直接使用
        // 否则从 base_color 反推 (base_color = SH_C0 * f_dc + 0.5)
        float dc_rgb[3];
        if (f_dc) {
            dc_rgb[0] = f_dc[idx * 3 + 0];
            dc_rgb[1] = f_dc[idx * 3 + 1];
            dc_rgb[2] = f_dc[idx * 3 + 2];
        } else {
            // 反推: f_dc = (base_color - 0.5) / SH_C0
            dc_rgb[0] = (g.base_color[0] - 0.5f) / SH_C0;
            dc_rgb[1] = (g.base_color[1] - 0.5f) / SH_C0;
            dc_rgb[2] = (g.base_color[2] - 0.5f) / SH_C0;
        }

        // --- 计算最终颜色 ---
        if (sh_degree == 0 || !cold) {
            // DC-only: 已经在 base_color 中，跳过
            // 但如果显式调用也重新计算保持一致
            g.base_color[0] = std::clamp(SH_C0 * dc_rgb[0] + 0.5f, 0.0f, 1.0f);
            g.base_color[1] = std::clamp(SH_C0 * dc_rgb[1] + 0.5f, 0.0f, 1.0f);
            g.base_color[2] = std::clamp(SH_C0 * dc_rgb[2] + 0.5f, 0.0f, 1.0f);
        } else {
            sh_dot_neon(basis, dc_rgb, cold[idx].sh_rest, sh_degree,
                        g.base_color);
        }
    }

    auto t_end = std::chrono::high_resolution_clock::now();
    stats.elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
}

// ============================================================================
// 打印统计
// ============================================================================

void print_sh_eval_stats(const SHEvalStats& stats) {
    printf("=== SH 颜色预计算统计 ===\n");
    printf("  处理图元数:   %u\n", stats.count);
    printf("  SH 阶数:      %d\n", stats.degree);
    printf("  耗时:         %.3f ms\n", stats.elapsed_ms);
    if (stats.count > 0 && stats.elapsed_ms > 0) {
        printf("  吞吐量:       %.1f M gaussians/s\n",
               stats.count / stats.elapsed_ms / 1000.0);
    }
    printf("========================\n");
}

}  // namespace mslgs
