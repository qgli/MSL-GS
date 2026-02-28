/**
 * @file gpu_projection.h
 * @brief GPU 投影管线 — 纯 C++ 接口
 *
 * 此头文件定义了 MSL-GS GPU 投影 Compute Shader 的 C++ 调度接口。
 * 所有 Objective-C++ / Metal 细节封装于 gpu_projection.mm 中。
 *
 * ===== 管线概要 =====
 *
 *   输入:
 *     - GaussianHotPayload*  hot          (UMA 共享内存)
 *     - uint32_t*            active_indices (CPU 剔除输出的存活索引)
 *     - ProjectionParamsCPU  params       (相机参数)
 *
 *   输出 (就地写入 hot[idx] 的 GPU 写区):
 *     - conic   [3]  : 逆 2D 协方差矩阵
 *     - mean2d  [2]  : 屏幕空间投影坐标
 *     - radius       : 像素空间 3σ 半径
 *     - depth        : 相机空间深度
 *
 *   副产物:
 *     - tile_counts[num_tiles] : 每个 tile 中的高斯计数 (atomic)
 */

#ifndef MSLGS_GPU_PROJECTION_H
#define MSLGS_GPU_PROJECTION_H

#include "types.h"
#include "metal_context.h"
#include <cstdint>
#include <cstddef>
#include <vector>
#include <string>

namespace mslgs {

// ============================================================================
// GPU 投影参数 (C++ 侧, 与 MSL ProjectionParams 镜像)
// ============================================================================

/**
 * @brief CPU 侧的投影参数结构体
 *
 * 内存布局必须与 shaders/common.h 中的 ProjectionParams 逐字节匹配。
 * 通过 setBytes 传入 GPU constant buffer。
 */
struct ProjectionParamsCPU {
    float    view_matrix[16];       ///< 4×4 row-major: world → camera
    float    proj_matrix[16];       ///< 4×4 row-major: perspective projection
    float    tan_fovx;
    float    tan_fovy;
    float    focal_x;
    float    focal_y;
    float    principal_x;
    float    principal_y;
    uint32_t img_width;
    uint32_t img_height;
    uint32_t num_gaussians;         ///< 当前帧存活高斯数
    uint32_t tile_size;             ///< 通常 16
    uint32_t num_tiles_x;
    uint32_t num_tiles_y;
};

// ============================================================================
// GPU 投影结果统计
// ============================================================================

struct GPUProjectionStats {
    uint32_t num_projected;         ///< 投影的高斯数
    uint32_t num_tiles;             ///< tile 总数
    double   elapsed_ms;            ///< GPU 执行耗时 (ms)
    bool     success;
    std::string error_message;
};

// ============================================================================
// GPU 投影管线 API
// ============================================================================

/**
 * @brief 初始化 GPU 投影管线
 *
 * 编译 projection.metal shader, 创建 Compute Pipeline State。
 * 需要在 metal_init() 之后调用。
 *
 * @param shader_path  projection.metal 文件路径（或 .metallib 路径）
 * @return 0 成功, <0 失败
 */
int gpu_projection_init(const char* shader_path);

/**
 * @brief 检查 GPU 投影管线是否已初始化
 */
bool gpu_projection_is_initialized();

/**
 * @brief 执行 GPU 投影 + Tile Binning
 *
 * @param hot             HotPayload 数组 (UMA 共享内存, 已绑定 Metal Buffer)
 * @param hot_buffer      已绑定的 Metal Buffer (hot payload)
 * @param active_indices  CPU 剔除输出的存活索引
 * @param num_active      存活高斯数
 * @param params          投影参数
 * @param tile_counts_out 输出: 每个 tile 的高斯计数
 * @param stats           输出: 执行统计
 * @return 0 成功, <0 失败
 */
int gpu_project_gaussians(
    GaussianHotPayload*        hot,
    MetalBuffer&               hot_buffer,
    const uint32_t*            active_indices,
    uint32_t                   num_active,
    const ProjectionParamsCPU& params,
    std::vector<uint32_t>&     tile_counts_out,
    GPUProjectionStats&        stats
);

/**
 * @brief 释放 GPU 投影管线资源
 */
void gpu_projection_shutdown();

}  // namespace mslgs

#endif  // MSLGS_GPU_PROJECTION_H
