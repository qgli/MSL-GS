/**
 * @file renderer.h
 * @brief 同步光栅化渲染器 — 纯 C++ 接口
 *
 * 此头文件定义了 MSL-GS 的光栅化渲染器接口。
 * Step 6.1 采用纯同步单缓冲模式 (Synchronous Single-Buffer),
 * 不涉及 MTLSharedEvent 异步双缓冲。
 *
 * ===== 渲染流程 =====
 *
 *   1. renderer_init()           — 编译 rasterize.metal, 创建 Render Pipeline State
 *   2. renderer_sync_base_color() — 非零拷贝 Buffer 的 base_color 同步
 *   3. renderer_render_frame()    — 提交渲染 Pass, waitUntilCompleted
 *   4. renderer_read_pixels()     — 从 Render Target 读回像素数据
 *   5. renderer_shutdown()        — 释放资源
 *
 * ===== 内存同步策略 =====
 *
 *   对非零拷贝 (is_no_copy == false) 的 HotPayload Buffer:
 *   - metal_bind_hot_payload 在绑定时复制全部数据到 Metal Buffer
 *   - CPU SH 预计算更新 base_color (offset 40-51) 到 CPU 数组
 *   - GPU 投影写入 conic/mean2d/radius/depth 到 Metal Buffer
 *   - 问题: SH 更新后 Metal Buffer 的 base_color 区域是陈旧的
 *   - 修复: renderer_sync_base_color 将 CPU 写区同步到 Metal Buffer
 */

#ifndef MSLGS_RENDERER_H
#define MSLGS_RENDERER_H

#include "types.h"
#include "metal_context.h"
#include "gpu_sorter.h"
#include <cstdint>
#include <vector>
#include <string>

namespace mslgs {

// ============================================================================
// 渲染配置
// ============================================================================

struct RendererConfig {
    uint32_t width;              ///< 渲染目标宽度 (像素)
    uint32_t height;             ///< 渲染目标高度 (像素)
    float    bg_r = 0.0f;       ///< 背景色 R
    float    bg_g = 0.0f;       ///< 背景色 G
    float    bg_b = 0.0f;       ///< 背景色 B
    uint32_t tile_size = 16;     ///< Tile 大小 (必须与投影/排序一致)
};

// ============================================================================
// 渲染统计
// ============================================================================

struct RendererStats {
    double   rasterize_ms;       ///< GPU 光栅化耗时 (ms)
    double   readback_ms;        ///< 像素回读耗时 (ms)
    bool     success;
    std::string error_message;
};

// ============================================================================
// 同步渲染器 API
// ============================================================================

/**
 * @brief 初始化渲染器
 *
 * 编译 rasterize.metal (全屏三角形顶点 + 片段着色器),
 * 创建 Render Pipeline State (RGBA8Unorm)。
 *
 * @param rasterize_shader_path  rasterize.metal 文件路径
 * @return 0 成功, <0 失败
 */
int renderer_init(const char* rasterize_shader_path);

/**
 * @brief 检查渲染器是否已初始化
 */
bool renderer_is_initialized();

/**
 * @brief 同步 CPU 写区 base_color 到 Metal Buffer
 *
 * 对非零拷贝 Buffer, 将 CPU SH 预计算更新的 base_color
 * (offset 40, 12 bytes) 拷贝至 Metal Buffer 的对应位置。
 * 零拷贝模式下此调用无操作。
 *
 * @param hot             HotPayload CPU 数组
 * @param hot_buffer      已绑定的 Metal Buffer
 * @param active_indices  存活高斯索引
 * @param num_active      存活高斯数
 */
void renderer_sync_base_color(
    GaussianHotPayload*  hot,
    MetalBuffer&         hot_buffer,
    const uint32_t*      active_indices,
    uint32_t             num_active);

/**
 * @brief 渲染一帧 (同步执行)
 *
 * 向 GPU 提交光栅化 Render Pass:
 *   1. 创建/复用 Render Target Texture
 *   2. 将 tile_offsets, tile_counts 上传到 GPU Buffer
 *   3. 设置全屏三角形 + Fragment Shader
 *   4. drawPrimitives(triangle, 3 vertices)
 *   5. waitUntilCompleted
 *
 * @param hot_buffer       HotPayload 的 Metal Buffer
 * @param tile_offsets     独占前缀和 (CPU 向量)
 * @param tile_counts      原始 tile 计数 (shader 内 K 截断)
 * @param kv_buffer        排好序的 KV Buffer (Metal Buffer)
 * @param config           渲染配置
 * @param stats            输出: 渲染统计
 * @return 0 成功, <0 失败
 */
int renderer_render_frame(
    MetalBuffer&                 hot_buffer,
    const std::vector<uint32_t>& tile_offsets,
    const std::vector<uint32_t>& tile_counts,
    MetalBuffer&                 kv_buffer,
    const RendererConfig&        config,
    RendererStats&               stats);

/**
 * @brief 从 Render Target 读回像素数据
 *
 * 将上一帧渲染结果读回为 RGBA8 字节数组。
 * 必须在 renderer_render_frame 成功后调用。
 *
 * @param width       渲染宽度
 * @param height      渲染高度
 * @param rgba_out    输出: RGBA 像素数据 (width * height * 4 bytes)
 * @return 0 成功, <0 失败
 */
int renderer_read_pixels(
    uint32_t              width,
    uint32_t              height,
    std::vector<uint8_t>& rgba_out);

/**
 * @brief 释放渲染器资源
 */
void renderer_shutdown();

}  // namespace mslgs

#endif  // MSLGS_RENDERER_H
