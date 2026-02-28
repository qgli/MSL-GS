/**
 * @file gpu_sorter.h
 * @brief GPU 片上排序管线 — 纯 C++ 接口
 *
 * 此头文件定义了 MSL-GS 的 Tile 空间分发 + Threadgroup 双调排序接口。
 * 所有 Objective-C++ / Metal 细节封装于 gpu_sorter.mm 中。
 *
 * ===== 管线概要 =====
 *
 *   阶段 1 — CPU 独占前缀和 (Exclusive Prefix Sum):
 *     tile_counts[num_tiles]  →  tile_offsets[num_tiles]
 *     计算 total_intersections, 分配 64-bit KV Buffer
 *
 *   阶段 2 — GPU 空间分发 (shaders/binning.metal):
 *     遍历存活高斯, 将 (depth, index) 散射到 KV Buffer
 *     使用 tile_offsets + per-tile 原子计数器
 *     K=1024 硬截断: 超过则丢弃
 *
 *   阶段 3 — GPU 片上双调排序 (shaders/bitonic_sort.metal):
 *     每 Tile 一个 Threadgroup, K 个线程
 *     加载→片上双调排序网络→写回
 *     前到后升序排列 (3DGS Alpha 混合要求)
 */

#ifndef MSLGS_GPU_SORTER_H
#define MSLGS_GPU_SORTER_H

#include "types.h"
#include "metal_context.h"
#include "gpu_projection.h"
#include <cstdint>
#include <cstddef>
#include <vector>
#include <string>

namespace mslgs {

// ============================================================================
// 常量
// ============================================================================

/// 每 Tile 最大高斯数上限 — 双调排序网络的 Threadgroup 宽度
constexpr uint32_t MAX_GAUSSIANS_PER_TILE = 1024;

// ============================================================================
// 排序管线统计
// ============================================================================

struct GPUSorterStats {
    uint32_t total_intersections;    ///< KV 对总数 (截断后)
    uint32_t max_per_tile;           ///< 单 tile 最大高斯数 (截断前)
    uint32_t truncated_tiles;        ///< 超过 K 被截断的 tile 数
    double   prefix_sum_ms;          ///< CPU 前缀和耗时 (ms)
    double   binning_ms;             ///< GPU 分发耗时 (ms)
    double   sort_ms;                ///< GPU 排序耗时 (ms)
    double   total_ms;               ///< 总耗时 (ms)
    bool     success;
    std::string error_message;
};

// ============================================================================
// GPU 排序管线 API
// ============================================================================

/**
 * @brief 初始化 GPU 排序管线
 *
 * 编译 binning.metal 和 bitonic_sort.metal,
 * 创建 Compute Pipeline State。
 * 需要在 metal_init() 之后调用。
 *
 * @param binning_shader_path   binning.metal 文件路径
 * @param sort_shader_path      bitonic_sort.metal 文件路径
 * @return 0 成功, <0 失败
 */
int gpu_sorter_init(const char* binning_shader_path,
                    const char* sort_shader_path);

/**
 * @brief 检查 GPU 排序管线是否已初始化
 */
bool gpu_sorter_is_initialized();

/**
 * @brief CPU 独占前缀和
 *
 * tile_counts → tile_offsets (exclusive prefix sum)
 * 截断: 每 tile 计数上限为 MAX_GAUSSIANS_PER_TILE
 *
 * @param tile_counts   输入: 每 tile 的高斯计数 (来自投影阶段)
 * @param tile_offsets   输出: 独占前缀和结果
 * @return total_intersections (截断后的 KV 对总数)
 */
uint32_t cpu_prefix_sum_exclusive(
    const std::vector<uint32_t>& tile_counts,
    std::vector<uint32_t>&       tile_offsets);

/**
 * @brief 执行完整排序管线: 前缀和 → GPU 分发 → GPU 双调排序
 *
 * @param hot             HotPayload 数组 (UMA 共享内存)
 * @param hot_buffer      已绑定的 Metal Buffer (hot payload)
 * @param active_indices  CPU 剔除输出的存活索引
 * @param num_active      存活高斯数
 * @param params          投影参数 (含 tile 信息)
 * @param tile_counts     来自投影阶段的 tile 计数
 * @param tile_offsets_out 输出: 前缀和结果
 * @param kv_buffer_out    输出: 排序后的 KV Buffer (Metal Buffer)
 * @param stats            输出: 执行统计
 * @return 0 成功, <0 失败
 */
int gpu_sort_tiles(
    GaussianHotPayload*          hot,
    MetalBuffer&                 hot_buffer,
    const uint32_t*              active_indices,
    uint32_t                     num_active,
    const ProjectionParamsCPU&   params,
    const std::vector<uint32_t>& tile_counts,
    std::vector<uint32_t>&       tile_offsets_out,
    MetalBuffer&                 kv_buffer_out,
    GPUSorterStats&              stats);

/**
 * @brief 释放 GPU 排序管线资源
 */
void gpu_sorter_shutdown();

// ============================================================================
// Pipeline State 访问器 (供异步管线合并 CommandBuffer 使用)
// ============================================================================

/**
 * @brief 获取 binning compute PSO (opaque → id<MTLComputePipelineState>)
 * @return nullptr if not initialized
 */
void* gpu_sorter_get_binning_pso();

/**
 * @brief 获取 bitonic sort compute PSO
 * @return nullptr if not initialized
 */
void* gpu_sorter_get_sort_pso();

}  // namespace mslgs

#endif  // MSLGS_GPU_SORTER_H
