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

// ============================================================================
// 异步双缓冲管线 API (Step 6.2 — Zero-Copy 2.0)
// ============================================================================
//
// 双缓冲策略: Slot[0] 和 Slot[1] 交替使用。
// 每帧 frame_index % 2 决定当前 Slot。
//
// 时序同步:
//   CPU Wait: 在写 Slot[i] 前, 等待 GPU 彻底完成上一轮对 Slot[i] 的读取。
//   GPU Signal: 在最终 CommandBuffer 编码 encodeSignalEvent, 释放 Slot。
//
// 管线编排: binning + bitonic_sort + rasterize 合并为单个 CommandBuffer,
// 提交后 CPU 不阻塞 (commit 无 waitUntilCompleted)。

static constexpr uint32_t NUM_RENDER_SLOTS = 2;

struct AsyncRenderStats {
    double   wait_fence_ms;       ///< CPU 等待 Slot 可用耗时 (ms)
    double   submit_ms;           ///< 命令编码 + 提交耗时 (ms)
    bool     success;
    std::string error_message;
};

/**
 * @brief 初始化异步双缓冲管线
 *
 * 编译 rasterize.metal, 创建 MTLSharedEvent + 双缓冲 RenderTarget。
 * 内部调用 renderer_init()。
 * 需要 gpu_sorter_init() 已完成 (获取 binning/sort PSO)。
 *
 * @param shader_dir  shaders/ 目录路径
 * @return 0 成功, <0 失败
 */
int renderer_async_init(const char* shader_dir);

/**
 * @brief 等待指定 Slot 的 GPU 读取完成
 *
 * 在 CPU 开始写 Slot[i] 的 HotPayload 前调用。
 * 通过 MTLSharedEvent + dispatch_semaphore 阻塞等待。
 * 首次使用的 Slot 立即返回 (无需等待)。
 *
 * @param slot_index  0 或 1
 */
void renderer_async_wait_slot(uint32_t slot_index);

/**
 * @brief 异步提交 排序 + 光栅化 (三合一 CommandBuffer)
 *
 * 将 binning、bitonic sort、fullscreen rasterize 编码入
 * 同一个 MTLCommandBuffer, 提交后立即返回 (不阻塞 CPU)。
 * GPU 完成后通过 encodeSignalEvent 释放 Slot。
 *
 * @param hot_buffer           HotPayload Metal Buffer (投影已完成)
 * @param active_indices       存活高斯索引数组
 * @param num_active           存活高斯数
 * @param proj_params          投影参数 (binning 需要)
 * @param tile_counts          原始 tile 计数 (投影输出)
 * @param tile_offsets         独占前缀和 (CPU 计算)
 * @param total_intersections  KV 总数
 * @param kv_buffer            预分配的 KV Buffer
 * @param config               渲染配置
 * @param slot_index           0 或 1
 * @param stats                输出统计
 * @return 0 成功, <0 失败
 */
int renderer_async_submit(
    MetalBuffer&                 hot_buffer,
    const uint32_t*              active_indices,
    uint32_t                     num_active,
    const ProjectionParamsCPU&   proj_params,
    const std::vector<uint32_t>& tile_counts,
    const std::vector<uint32_t>& tile_offsets,
    uint32_t                     total_intersections,
    MetalBuffer&                 kv_buffer,
    const RendererConfig&        config,
    uint32_t                     slot_index,
    AsyncRenderStats&            stats);

/**
 * @brief 等待 Slot 完成并读回像素
 */
int renderer_async_read_pixels(
    uint32_t              slot_index,
    uint32_t              width,
    uint32_t              height,
    std::vector<uint8_t>& rgba_out);

/**
 * @brief 获取 Slot 的 Render Target Texture (opaque → id<MTLTexture>)
 *
 * 供 MTKView 直接 blit 到 drawable, 避免 CPU readback。
 * 调用前应确保 slot 的 GPU 工作已完成 (wait_slot)。
 *
 * @return void* (id<MTLTexture>), 若 slot 未初始化则为 nullptr
 */
void* renderer_async_get_slot_texture(uint32_t slot_index);

/**
 * @brief 等待所有未完成的 GPU 工作
 */
void renderer_async_flush();

/**
 * @brief 释放异步管线资源
 *
 * 内部调用 renderer_shutdown()。
 */
void renderer_async_shutdown();

}  // namespace mslgs

#endif  // MSLGS_RENDERER_H
