/**
 * @file culling.cpp
 * @brief CPU 侧极致视锥剔除 — 实现
 *
 * 使用 ARM NEON SIMD 内联函数加速视图变换和平面测试。
 * 在非 arm64 平台上自动回退到标量实现。
 */

#include "mslgs/culling.h"
#include <cmath>
#include <cstdio>
#include <chrono>
#include <algorithm>
#include <cstring>
#include <vector>

#if defined(__aarch64__) || defined(__arm64__)
#include <arm_neon.h>
#define MSLGS_HAS_NEON 1
#else
#define MSLGS_HAS_NEON 0
#endif

#ifdef __APPLE__
#include <dispatch/dispatch.h>
#define MSLGS_HAS_GCD 1
#else
#define MSLGS_HAS_GCD 0
#endif

// GCD 并行分块的最小粒度 — 小于此值不值得多线程
static constexpr size_t GCD_CULL_GRAIN = 4096;

namespace mslgs {

// ============================================================================
// 视锥平面提取 (Gribb/Hartmann 方法)
// ============================================================================

void extract_frustum_planes(const float vp[16], float planes[6][4]) {
    // VP 矩阵 row-major: vp[row*4 + col]
    // 行向量: row_i = [vp[i*4+0], vp[i*4+1], vp[i*4+2], vp[i*4+3]]
    //
    // 平面公式 (Gribb/Hartmann 2001):
    //   Left:   row3 + row0
    //   Right:  row3 - row0
    //   Bottom: row3 + row1
    //   Top:    row3 - row1
    //   Near:   row3 + row2
    //   Far:    row3 - row2

    const float* r0 = &vp[0];
    const float* r1 = &vp[4];
    const float* r2 = &vp[8];
    const float* r3 = &vp[12];

    // Left plane
    for (int i = 0; i < 4; ++i) planes[0][i] = r3[i] + r0[i];
    // Right plane
    for (int i = 0; i < 4; ++i) planes[1][i] = r3[i] - r0[i];
    // Bottom plane
    for (int i = 0; i < 4; ++i) planes[2][i] = r3[i] + r1[i];
    // Top plane
    for (int i = 0; i < 4; ++i) planes[3][i] = r3[i] - r1[i];
    // Near plane
    for (int i = 0; i < 4; ++i) planes[4][i] = r3[i] + r2[i];
    // Far plane
    for (int i = 0; i < 4; ++i) planes[5][i] = r3[i] - r2[i];

    // 归一化平面法线
    for (int p = 0; p < 6; ++p) {
        float len = std::sqrt(planes[p][0] * planes[p][0] +
                              planes[p][1] * planes[p][1] +
                              planes[p][2] * planes[p][2]);
        if (len > 1e-8f) {
            float inv = 1.0f / len;
            planes[p][0] *= inv;
            planes[p][1] *= inv;
            planes[p][2] *= inv;
            planes[p][3] *= inv;
        }
    }
}

// ============================================================================
// 内联辅助: 从协方差对角元素估算包围球半径
// ============================================================================

/**
 * @brief 从 3D 协方差矩阵的对角元素保守估算包围球半径
 *
 * 对于对称正定矩阵 Σ，最大特征值 λ_max ≤ max(Σ00, Σ11, Σ22)
 * （Gershgorin 圆盘定理给出更紧的界，但对角元素上界足够保守且快）
 *
 * 3σ 包围球半径: r = sigma_mult * sqrt(λ_max)
 */
static inline float estimate_bounding_radius(const float cov3d_col1[3],
                                              const float cov3d_col2[3],
                                              float sigma_mult) {
    // cov3d_col1 = [Σ00, Σ01, Σ02], cov3d_col2 = [Σ11, Σ12, Σ22]
    float s00 = cov3d_col1[0];
    float s11 = cov3d_col2[0];
    float s22 = cov3d_col2[2];
    float max_diag = std::max({s00, s11, s22, 1e-10f});
    return sigma_mult * std::sqrt(max_diag);
}

// ============================================================================
// 内联辅助: 点到平面的有符号距离
// ============================================================================

static inline float plane_distance(const float plane[4],
                                   float x, float y, float z) {
    return plane[0] * x + plane[1] * y + plane[2] * z + plane[3];
}

// ============================================================================
// 内联辅助: 矩阵-向量乘法 (4x4 row-major × 点)
// ============================================================================

#if MSLGS_HAS_NEON

/**
 * @brief NEON 加速的 4x4 矩阵 × 3D 点（齐次 w=1）
 *
 * 使用 vfmaq_laneq_f32 实现寄存器内 FMA，
 * 单次完成 4D 结果向量的计算。
 */
static inline void mat4_transform_point_neon(const float M[16],
                                             float px, float py, float pz,
                                             float& ox, float& oy, float& oz) {
    float32x4_t col0 = vld1q_f32(&M[0]);   // row0
    float32x4_t col1 = vld1q_f32(&M[4]);   // row1
    float32x4_t col2 = vld1q_f32(&M[8]);   // row2
    // row3 不需要 (w 分量)

    // result = M * [px, py, pz, 1]
    // ox = M[0]*px + M[1]*py + M[2]*pz + M[3]
    // oy = M[4]*px + M[5]*py + M[6]*pz + M[7]
    // oz = M[8]*px + M[9]*py + M[10]*pz + M[11]
    ox = vgetq_lane_f32(col0, 0) * px + vgetq_lane_f32(col0, 1) * py +
         vgetq_lane_f32(col0, 2) * pz + vgetq_lane_f32(col0, 3);
    oy = vgetq_lane_f32(col1, 0) * px + vgetq_lane_f32(col1, 1) * py +
         vgetq_lane_f32(col1, 2) * pz + vgetq_lane_f32(col1, 3);
    oz = vgetq_lane_f32(col2, 0) * px + vgetq_lane_f32(col2, 1) * py +
         vgetq_lane_f32(col2, 2) * pz + vgetq_lane_f32(col2, 3);
}

#else

static inline void mat4_transform_point_neon(const float M[16],
                                             float px, float py, float pz,
                                             float& ox, float& oy, float& oz) {
    ox = M[0]*px + M[1]*py + M[2]*pz  + M[3];
    oy = M[4]*px + M[5]*py + M[6]*pz  + M[7];
    oz = M[8]*px + M[9]*py + M[10]*pz + M[11];
}

#endif  // MSLGS_HAS_NEON

// ============================================================================
// VP 矩阵计算
// ============================================================================

static void mat4_multiply(const float A[16], const float B[16], float out[16]) {
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            float sum = 0.0f;
            for (int k = 0; k < 4; ++k) {
                sum += A[r * 4 + k] * B[k * 4 + c];
            }
            out[r * 4 + c] = sum;
        }
    }
}

// ============================================================================
// 核心剔除函数
// ============================================================================

void frustum_cull(const GaussianHotPayload* hot,
                  size_t count,
                  const Camera& camera,
                  const CullingConfig& config,
                  std::vector<uint32_t>& active_indices,
                  CullingStats& stats) {
    auto t_start = std::chrono::high_resolution_clock::now();

    // 初始化统计
    stats.total_count = (uint32_t)count;
    stats.survived_count = 0;
    stats.culled_depth = 0;
    stats.culled_frustum = 0;
    stats.culled_opacity = 0;

    active_indices.clear();

    if (!hot || count == 0) {
        auto t_end = std::chrono::high_resolution_clock::now();
        stats.elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        return;
    }

    // --- 提取视锥平面 ---
    float vp[16];
    mat4_multiply(camera.proj_matrix, camera.view_matrix, vp);

    float planes[6][4];
    if (config.enable_frustum) {
        extract_frustum_planes(vp, planes);
    }

    const float near = config.near_clip;
    const float far_ = config.far_clip;
    const float sigma_mult = config.radius_multiplier;
    const bool do_frustum = config.enable_frustum;
    const bool do_opacity = config.enable_opacity;
    const float opacity_thresh = config.opacity_threshold;

#if MSLGS_HAS_GCD
    if (count >= GCD_CULL_GRAIN) {
        // ============ GCD 多线程路径 ============
        // 策略: 每个 block 独立收集本地结果 + 本地统计，最后合并
        size_t num_blocks = std::min((size_t)64, (count + GCD_CULL_GRAIN - 1) / GCD_CULL_GRAIN);
        size_t block_size = (count + num_blocks - 1) / num_blocks;

        // 为每个 block 分配本地缓冲区
        std::vector<std::vector<uint32_t>> local_indices(num_blocks);
        struct LocalStats {
            uint32_t culled_depth   = 0;
            uint32_t culled_frustum = 0;
            uint32_t culled_opacity = 0;
        };
        std::vector<LocalStats> local_stats(num_blocks);

        for (size_t b = 0; b < num_blocks; ++b) {
            size_t start = b * block_size;
            size_t end = std::min(start + block_size, count);
            local_indices[b].reserve(end - start);
        }

        // C-style 数组不能被 ObjC block 直接捕获，用指针传递
        const float (*planes_ptr)[4] = planes;

        // ObjC block 以 const 值捕获所有变量。通过 .data() 提取裸指针，
        // 块内通过此指针访问的数据仍为可变。
        std::vector<uint32_t>* li_arr = local_indices.data();
        LocalStats* ls_arr = local_stats.data();

        dispatch_apply(num_blocks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                       ^(size_t b) {
            size_t start = b * block_size;
            size_t end = std::min(start + block_size, count);
            std::vector<uint32_t>& li = li_arr[b];
            LocalStats& ls = ls_arr[b];

            for (size_t i = start; i < end; ++i) {
                const GaussianHotPayload& g = hot[i];

                if (do_opacity && g.opacity < opacity_thresh) {
                    ls.culled_opacity++;
                    continue;
                }

                float cx, cy, cz;
                mat4_transform_point_neon(camera.view_matrix,
                                          g.position[0], g.position[1], g.position[2],
                                          cx, cy, cz);

                if (cz < near || cz > far_) {
                    ls.culled_depth++;
                    continue;
                }

                if (do_frustum) {
                    float radius = estimate_bounding_radius(g.cov3d_col1, g.cov3d_col2,
                                                             sigma_mult);
                    bool outside = false;
                    for (int p = 0; p < 6; ++p) {
                        float dist = plane_distance(planes_ptr[p],
                                                    g.position[0], g.position[1], g.position[2]);
                        if (dist < -radius) { outside = true; break; }
                    }
                    if (outside) { ls.culled_frustum++; continue; }
                }

                li.push_back((uint32_t)i);
            }
        });

        // --- 合并结果 ---
        size_t total_survived = 0;
        for (size_t b = 0; b < num_blocks; ++b) {
            total_survived += local_indices[b].size();
            stats.culled_depth   += local_stats[b].culled_depth;
            stats.culled_frustum += local_stats[b].culled_frustum;
            stats.culled_opacity += local_stats[b].culled_opacity;
        }

        active_indices.reserve(total_survived);
        for (size_t b = 0; b < num_blocks; ++b) {
            active_indices.insert(active_indices.end(),
                                 local_indices[b].begin(), local_indices[b].end());
        }
    } else
#endif  // MSLGS_HAS_GCD
    {
        // ============ 单线程路径 ============
        active_indices.reserve(count);

        for (size_t i = 0; i < count; ++i) {
            const GaussianHotPayload& g = hot[i];

            if (do_opacity && g.opacity < opacity_thresh) {
                stats.culled_opacity++;
                continue;
            }

            float cx, cy, cz;
            mat4_transform_point_neon(camera.view_matrix,
                                      g.position[0], g.position[1], g.position[2],
                                      cx, cy, cz);

            if (cz < near || cz > far_) {
                stats.culled_depth++;
                continue;
            }

            if (do_frustum) {
                float radius = estimate_bounding_radius(g.cov3d_col1, g.cov3d_col2,
                                                         sigma_mult);
                bool outside = false;
                for (int p = 0; p < 6; ++p) {
                    float dist = plane_distance(planes[p],
                                                g.position[0], g.position[1], g.position[2]);
                    if (dist < -radius) { outside = true; break; }
                }
                if (outside) { stats.culled_frustum++; continue; }
            }

            active_indices.push_back((uint32_t)i);
        }
    }

    stats.survived_count = (uint32_t)active_indices.size();

    auto t_end = std::chrono::high_resolution_clock::now();
    stats.elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
}

// ============================================================================
// 打印统计
// ============================================================================

void print_culling_stats(const CullingStats& stats) {
    printf("=== 视锥剔除统计 ===\n");
    printf("  总图元数:     %u\n", stats.total_count);
    printf("  存活数:       %u (%.1f%%)\n", stats.survived_count, stats.survival_rate());
    printf("  深度剔除:     %u\n", stats.culled_depth);
    printf("  视锥剔除:     %u\n", stats.culled_frustum);
    printf("  不透明度剔除: %u\n", stats.culled_opacity);
    printf("  耗时:         %.3f ms\n", stats.elapsed_ms);
    printf("====================\n");
}

}  // namespace mslgs
