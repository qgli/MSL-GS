/**
 * @file culling.h
 * @brief CPU 侧极致视锥剔除 (Frustum Culling)
 *
 * 给定 Camera Pose (View Matrix + Projection Matrix)，高效剔除所有
 * 不在视锥体内的高斯图元，输出存活的索引列表。
 *
 * ===== 剔除策略 =====
 *
 *   对每个高斯图元，执行两级剔除:
 *
 *   Level 1: 深度剔除 (Depth Culling)
 *     将图元中心变换到相机空间，检查 z > near_clip。
 *     不在相机前方的图元立即丢弃。
 *
 *   Level 2: 包围球视锥测试 (Bounding Sphere Frustum Test)
 *     利用 3D 协方差矩阵的最大特征值估算包围球半径:
 *       radius ≈ 3σ * sqrt(max(Σ00, Σ11, Σ22))
 *     （这是保守估计——取对角元素最大值的平方根作为最大主轴方向尺度）
 *     将包围球中心投影到相机空间后，检查其是否完全在视锥 6 个平面的外侧。
 *
 *   Level 3: 贡献度剔除 (Contribution Culling, 可选)
 *     不透明度 < threshold 的图元可提前剔除，进一步减轻 GPU 负载。
 *
 * ===== NEON 优化 =====
 *
 *   在 Apple Silicon (arm64) 上，使用 ARM NEON SIMD 内联函数加速:
 *   - vld1q_f32: 一次加载 4 个 float
 *   - vfmaq_f32: FMA (fused multiply-add)
 *   - 4 路展开循环实现批量视图变换
 *
 *   在非 arm64 平台上自动回退到标量 C++ 实现。
 */

#ifndef MSLGS_CULLING_H
#define MSLGS_CULLING_H

#include "types.h"
#include <cstdint>
#include <cstddef>
#include <vector>

namespace mslgs {

// ============================================================================
// Camera 定义
// ============================================================================

/**
 * @brief 相机参数（View + Projection 矩阵）
 *
 * 矩阵使用 row-major 4x4 float 数组。
 * view_matrix: world → camera 变换
 * proj_matrix: camera → NDC 变换
 */
struct Camera {
    float view_matrix[16];   ///< 4x4 row-major: world → camera space
    float proj_matrix[16];   ///< 4x4 row-major: perspective projection
    float position[3];       ///< 相机世界坐标 (用于计算视线方向)
    float near_clip;         ///< 近裁剪面距离 (默认 0.3)
    float far_clip;          ///< 远裁剪面距离 (默认 1000.0)
    uint32_t width;          ///< 屏幕宽度 (像素)
    uint32_t height;         ///< 屏幕高度 (像素)
};

// ============================================================================
// 剔除配置
// ============================================================================

struct CullingConfig {
    float near_clip          = 0.3f;     ///< 深度剔除阈值
    float far_clip           = 1000.0f;  ///< 远裁剪面
    float opacity_threshold  = 1.0f/255.0f; ///< 贡献度剔除阈值 (0 = 禁用)
    float radius_multiplier  = 3.0f;     ///< 包围球 σ 倍数 (3σ 覆盖 99.7%)
    bool  enable_frustum     = true;     ///< 启用视锥平面测试
    bool  enable_opacity     = true;     ///< 启用不透明度剔除
};

// ============================================================================
// 剔除结果统计
// ============================================================================

struct CullingStats {
    uint32_t total_count;          ///< 总图元数
    uint32_t survived_count;       ///< 存活数
    uint32_t culled_depth;         ///< 深度剔除数
    uint32_t culled_frustum;       ///< 视锥剔除数
    uint32_t culled_opacity;       ///< 不透明度剔除数
    double   elapsed_ms;           ///< 耗时 (毫秒)
    float    survival_rate() const {
        return total_count > 0
            ? (float)survived_count / (float)total_count * 100.0f
            : 0.0f;
    }
};

// ============================================================================
// 视锥平面提取
// ============================================================================

/**
 * @brief 从 VP 矩阵 (View * Projection) 提取 6 个视锥平面 (Gribb/Hartmann 方法)
 *
 * 每个平面存储为 float[4]: (A, B, C, D) 使得 Ax + By + Cz + D ≥ 0 表示在内侧。
 * 平面顺序: Left, Right, Bottom, Top, Near, Far
 *
 * @param vp       16 元素的 VP 矩阵 (row-major)
 * @param planes   输出 6×4 float 数组
 */
void extract_frustum_planes(const float vp[16], float planes[6][4]);

// ============================================================================
// 核心剔除函数
// ============================================================================

/**
 * @brief CPU 侧视锥剔除
 *
 * 遍历所有 HotPayload 图元，执行多级剔除，返回存活索引。
 *
 * 性能特性:
 *   - 使用 NEON 加速视图变换 (arm64)
 *   - 预先提取视锥平面，避免逐图元重复计算
 *   - 线性扫描 + push_back，缓存友好
 *   - reserve(N) 预分配输出向量，避免动态扩容
 *
 * @param hot            HotPayload 数组
 * @param count          图元数量
 * @param camera         相机参数
 * @param config         剔除配置
 * @param active_indices 输出: 存活图元的索引列表
 * @param stats          输出: 剔除统计
 */
void frustum_cull(const GaussianHotPayload* hot,
                  size_t count,
                  const Camera& camera,
                  const CullingConfig& config,
                  std::vector<uint32_t>& active_indices,
                  CullingStats& stats);

/**
 * @brief 打印剔除统计
 */
void print_culling_stats(const CullingStats& stats);

}  // namespace mslgs

#endif  // MSLGS_CULLING_H
