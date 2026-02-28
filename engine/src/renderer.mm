/**
 * @file renderer.mm
 * @brief 同步 + 异步光栅化渲染器 — Objective-C++ 实现
 *
 * 负责:
 *   Step 6.1 (同步):
 *     编译 rasterize.metal → Render Pipeline State
 *     同步渲染一帧 (waitUntilCompleted)
 *     像素回读 (getBytes)
 *
 *   Step 6.2 (异步双缓冲):
 *     MTLSharedEvent 跨处理器时序同步
 *     双缓冲 RenderTarget Texture
 *     binning + sort + rasterize 三合一 CommandBuffer
 *     异步提交 (commit 无 wait), Signal 释放 Slot
 *
 * 全部 Metal 对象通过 ARC 管理 (-fobjc-arc)。
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <algorithm>

#include "mslgs/renderer.h"
#include "mslgs/gpu_sorter.h"  // MAX_GAUSSIANS_PER_TILE, PSO accessors

namespace {

// ============================================================================
// 内部状态
// ============================================================================

struct InternalRenderer {
    id<MTLRenderPipelineState> pipeline     = nil;
    id<MTLLibrary>             library      = nil;
    id<MTLTexture>             render_target = nil;
    uint32_t rt_width  = 0;
    uint32_t rt_height = 0;
    bool     initialized = false;
    std::string error;

    // ── 异步双缓冲状态 (Step 6.2) ──
    id<MTLSharedEvent>         shared_event    = nil;
    MTLSharedEventListener*    event_listener  = nil;
    id<MTLTexture>             slot_textures[2] = {nil, nil};
    uint32_t                   slot_tex_w[2]    = {0, 0};
    uint32_t                   slot_tex_h[2]    = {0, 0};
    uint64_t                   next_signal      = 1;
    uint64_t                   slot_signal[2]   = {0, 0};
    bool                       async_initialized = false;
};

InternalRenderer& get_renderer() {
    static InternalRenderer r;
    return r;
}

// ============================================================================
// RasterizeParams 的 C++ 镜像 (32 bytes, 与 MSL 逐字节一致)
// ============================================================================

struct RasterizeParamsCPU {
    uint32_t img_width;
    uint32_t img_height;
    uint32_t num_tiles_x;
    uint32_t num_tiles_y;
    float    bg_r, bg_g, bg_b;
    uint32_t max_gaussians_per_tile;
};

static_assert(sizeof(RasterizeParamsCPU) == 32,
    "RasterizeParamsCPU 必须与 MSL RasterizeParams 同为 32 字节");

// ============================================================================
// 辅助: 创建或更新 Render Target Texture
// ============================================================================

static id<MTLTexture> ensure_render_target(
    id<MTLDevice> device,
    uint32_t width, uint32_t height,
    InternalRenderer& r)
{
    if (r.render_target && r.rt_width == width && r.rt_height == height) {
        return r.render_target;
    }

    MTLTextureDescriptor* desc = [[MTLTextureDescriptor alloc] init];
    desc.textureType = MTLTextureType2D;
    desc.pixelFormat = MTLPixelFormatRGBA8Unorm;
    desc.width  = width;
    desc.height = height;
    desc.usage  = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    desc.storageMode = MTLStorageModeShared;   // Apple Silicon: CPU 可直接读回

    r.render_target = [device newTextureWithDescriptor:desc];
    if (!r.render_target) {
        r.error = "Render Target Texture 创建失败";
        return nil;
    }

    r.rt_width  = width;
    r.rt_height = height;
    return r.render_target;
}

// ============================================================================
// 辅助: 创建或更新 Slot 专用 Texture
// ============================================================================

static id<MTLTexture> ensure_slot_texture(
    id<MTLDevice> device,
    uint32_t width, uint32_t height,
    uint32_t slot,
    InternalRenderer& r)
{
    if (r.slot_textures[slot] &&
        r.slot_tex_w[slot] == width &&
        r.slot_tex_h[slot] == height) {
        return r.slot_textures[slot];
    }

    MTLTextureDescriptor* desc = [[MTLTextureDescriptor alloc] init];
    desc.textureType = MTLTextureType2D;
    desc.pixelFormat = MTLPixelFormatRGBA8Unorm;
    desc.width  = width;
    desc.height = height;
    desc.usage  = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    desc.storageMode = MTLStorageModeShared;

    r.slot_textures[slot] = [device newTextureWithDescriptor:desc];
    r.slot_tex_w[slot]    = width;
    r.slot_tex_h[slot]    = height;
    return r.slot_textures[slot];
}

}  // anonymous namespace


namespace mslgs {

// ============================================================================
// 初始化: 编译 rasterize.metal → Render Pipeline State
// ============================================================================

int renderer_init(const char* rasterize_shader_path) {
    InternalRenderer& r = get_renderer();
    if (r.initialized) return 0;

    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)metal_get_device();
        if (!device) {
            r.error = "Metal 设备未初始化";
            return -1;
        }

        NSError* error = nil;
        NSString* path = [NSString stringWithUTF8String:rasterize_shader_path];

        // ── 读取 shader 源文件 ──
        NSString* source = [NSString stringWithContentsOfFile:path
                                                     encoding:NSUTF8StringEncoding
                                                        error:&error];
        if (!source) {
            r.error = "无法读取 rasterize shader: ";
            r.error += [[error localizedDescription] UTF8String];
            return -2;
        }

        // ── 内联替换 #include "common.h" ──
        NSString* dir = [path stringByDeletingLastPathComponent];
        NSString* commonPath = [dir stringByAppendingPathComponent:@"common.h"];
        NSString* commonSrc = [NSString stringWithContentsOfFile:commonPath
                                                        encoding:NSUTF8StringEncoding
                                                           error:&error];
        if (!commonSrc) {
            r.error = "无法读取 common.h: ";
            r.error += [[error localizedDescription] UTF8String];
            return -2;
        }

        NSString* combined = [source stringByReplacingOccurrencesOfString:@"#include \"common.h\""
                                                              withString:commonSrc];

        // ── 编译 Metal Library ──
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        r.library = [device newLibraryWithSource:combined options:opts error:&error];
        if (!r.library) {
            r.error = "Rasterize shader 编译失败: ";
            if (error) r.error += [[error localizedDescription] UTF8String];
            return -3;
        }

        // ── 获取顶点 & 片段函数 ──
        id<MTLFunction> vertFunc = [r.library newFunctionWithName:@"fullscreen_vertex"];
        if (!vertFunc) {
            r.error = "未找到顶点函数 fullscreen_vertex";
            return -4;
        }

        id<MTLFunction> fragFunc = [r.library newFunctionWithName:@"rasterize_fragment"];
        if (!fragFunc) {
            r.error = "未找到片段函数 rasterize_fragment";
            return -4;
        }

        // ── 创建 Render Pipeline State ──
        MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
        rpd.vertexFunction   = vertFunc;
        rpd.fragmentFunction = fragFunc;
        rpd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;

        r.pipeline = [device newRenderPipelineStateWithDescriptor:rpd error:&error];
        if (!r.pipeline) {
            r.error = "Render Pipeline State 创建失败: ";
            if (error) r.error += [[error localizedDescription] UTF8String];
            return -5;
        }

        r.initialized = true;
    }

    printf("[renderer] 初始化完成 — Render Pipeline State 创建成功\n");
    return 0;
}

bool renderer_is_initialized() {
    return get_renderer().initialized;
}

// ============================================================================
// base_color 同步 (CPU → Metal Buffer, 非零拷贝模式)
// ============================================================================

void renderer_sync_base_color(
    GaussianHotPayload*  hot,
    MetalBuffer&         hot_buffer,
    const uint32_t*      active_indices,
    uint32_t             num_active)
{
    // 零拷贝模式: CPU 和 GPU 共享同一内存, 无需同步
    if (hot_buffer.is_no_copy) return;

    // 非零拷贝模式: 将 CPU 数组的 base_color 区域复制到 Metal Buffer
    // base_color 在 HotPayload 中的偏移: 40 bytes, 长度: 12 bytes (3 × float)
    const size_t STRIDE     = sizeof(GaussianHotPayload);  // 128
    const size_t BC_OFFSET  = 40;     // base_color 字段偏移
    const size_t BC_SIZE    = 12;     // 3 × float = 12 bytes

    uint8_t*       dst = (uint8_t*)hot_buffer.contents;
    const uint8_t* src = (const uint8_t*)hot;

    for (uint32_t t = 0; t < num_active; ++t) {
        uint32_t idx = active_indices[t];
        size_t off = (size_t)idx * STRIDE;
        memcpy(dst + off + BC_OFFSET, src + off + BC_OFFSET, BC_SIZE);
    }
}

// ============================================================================
// 渲染一帧 (同步执行)
// ============================================================================

int renderer_render_frame(
    MetalBuffer&                 hot_buffer,
    const std::vector<uint32_t>& tile_offsets,
    const std::vector<uint32_t>& tile_counts,
    MetalBuffer&                 kv_buffer,
    const RendererConfig&        config,
    RendererStats&               stats)
{
    stats = {};
    stats.success = false;

    InternalRenderer& r = get_renderer();
    if (!r.initialized) {
        stats.error_message = "渲染器未初始化";
        return -1;
    }

    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)metal_get_device();
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)metal_get_command_queue();

        uint32_t width  = config.width;
        uint32_t height = config.height;
        uint32_t tile_size = config.tile_size > 0 ? config.tile_size : 16;
        uint32_t num_tiles_x = (width  + tile_size - 1) / tile_size;
        uint32_t num_tiles_y = (height + tile_size - 1) / tile_size;

        // ── 创建/复用 Render Target ──
        id<MTLTexture> texture = ensure_render_target(device, width, height, r);
        if (!texture) {
            stats.error_message = r.error;
            return -2;
        }

        // ── 上传 tile_offsets 和 tile_counts 到 GPU Buffer ──
        size_t tiles_bytes = tile_offsets.size() * sizeof(uint32_t);
        id<MTLBuffer> buf_tile_offsets = [device newBufferWithBytes:tile_offsets.data()
                                                             length:tiles_bytes
                                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_tile_counts = [device newBufferWithBytes:tile_counts.data()
                                                            length:tiles_bytes
                                                           options:MTLResourceStorageModeShared];
        if (!buf_tile_offsets || !buf_tile_counts) {
            stats.error_message = "tile Buffer 创建失败";
            return -3;
        }

        // ── 填充 RasterizeParams ──
        RasterizeParamsCPU rp;
        rp.img_width              = width;
        rp.img_height             = height;
        rp.num_tiles_x            = num_tiles_x;
        rp.num_tiles_y            = num_tiles_y;
        rp.bg_r                   = config.bg_r;
        rp.bg_g                   = config.bg_g;
        rp.bg_b                   = config.bg_b;
        rp.max_gaussians_per_tile = MAX_GAUSSIANS_PER_TILE;

        // ── 设置 Render Pass ──
        MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd.colorAttachments[0].texture    = texture;
        rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpd.colorAttachments[0].clearColor = MTLClearColorMake(
            config.bg_r, config.bg_g, config.bg_b, 1.0);
        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;

        // ── 创建 Command Buffer + Render Encoder ──
        id<MTLCommandBuffer> cmdBuf = [queue commandBuffer];
        id<MTLRenderCommandEncoder> enc = [cmdBuf renderCommandEncoderWithDescriptor:rpd];

        [enc setRenderPipelineState:r.pipeline];

        // ── 设置视口 ──
        MTLViewport viewport;
        viewport.originX = 0;
        viewport.originY = 0;
        viewport.width   = (double)width;
        viewport.height  = (double)height;
        viewport.znear   = 0.0;
        viewport.zfar    = 1.0;
        [enc setViewport:viewport];

        // ── 片段着色器 Buffer 绑定 ──
        id<MTLBuffer> buf_hot = (__bridge id<MTLBuffer>)hot_buffer.handle;
        id<MTLBuffer> buf_kv  = (__bridge id<MTLBuffer>)kv_buffer.handle;

        [enc setFragmentBuffer:buf_hot           offset:0 atIndex:0];  // payloads
        [enc setFragmentBuffer:buf_tile_offsets  offset:0 atIndex:1];  // tile_offsets
        [enc setFragmentBuffer:buf_tile_counts   offset:0 atIndex:2];  // tile_counts
        [enc setFragmentBuffer:buf_kv            offset:0 atIndex:3];  // kv_buffer
        [enc setFragmentBytes:&rp                length:sizeof(RasterizeParamsCPU) atIndex:4];

        // ── 绘制全屏三角形: 3 个顶点 ──
        auto t0 = std::chrono::high_resolution_clock::now();
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [enc endEncoding];

        [cmdBuf commit];
        [cmdBuf waitUntilCompleted];
        auto t1 = std::chrono::high_resolution_clock::now();

        stats.rasterize_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        if ([cmdBuf error]) {
            stats.error_message = "GPU 光栅化错误: ";
            stats.error_message += [[[cmdBuf error] localizedDescription] UTF8String];
            return -4;
        }

        stats.success = true;
    }

    return 0;
}

// ============================================================================
// 像素回读
// ============================================================================

int renderer_read_pixels(
    uint32_t              width,
    uint32_t              height,
    std::vector<uint8_t>& rgba_out)
{
    InternalRenderer& r = get_renderer();

    if (!r.render_target) {
        return -1;
    }

    // 验证维度
    if (r.rt_width != width || r.rt_height != height) {
        return -2;
    }

    @autoreleasepool {
        auto t0 = std::chrono::high_resolution_clock::now();

        size_t total_bytes = (size_t)width * height * 4;
        rgba_out.resize(total_bytes);

        MTLRegion region = MTLRegionMake2D(0, 0, width, height);
        NSUInteger bytesPerRow = (NSUInteger)width * 4;

        [r.render_target getBytes:rgba_out.data()
                      bytesPerRow:bytesPerRow
                       fromRegion:region
                      mipmapLevel:0];

        auto t1 = std::chrono::high_resolution_clock::now();
        double readback_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        printf("[renderer] 像素回读: %ux%u, %.2f ms\n", width, height, readback_ms);
    }

    return 0;
}

// ============================================================================
// 释放
// ============================================================================

void renderer_shutdown() {
    InternalRenderer& r = get_renderer();
    @autoreleasepool {
        r.pipeline      = nil;
        r.library       = nil;
        r.render_target = nil;
    }
    r.rt_width  = 0;
    r.rt_height = 0;
    r.initialized = false;
    r.error.clear();
    printf("[renderer] 已释放\n");
}

// ============================================================================
// ============================================================================
//
//   异步双缓冲管线 (Step 6.2 — Zero-Copy 2.0)
//
// ============================================================================
// ============================================================================

// ============================================================================
// 初始化: 创建 MTLSharedEvent + 双缓冲 Texture
// ============================================================================

int renderer_async_init(const char* shader_dir) {
    InternalRenderer& r = get_renderer();
    if (r.async_initialized) return 0;

    // 先初始化同步渲染器 (编译 rasterize.metal)
    std::string rasterize_path = std::string(shader_dir) + "/rasterize.metal";
    int ret = renderer_init(rasterize_path.c_str());
    if (ret != 0) return ret;

    // 验证 sort PSO 已就绪
    if (!gpu_sorter_get_binning_pso() || !gpu_sorter_get_sort_pso()) {
        r.error = "gpu_sorter 未初始化, 无法获取 PSO";
        return -10;
    }

    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)metal_get_device();

        // ── 创建 MTLSharedEvent ──
        r.shared_event = [device newSharedEvent];
        if (!r.shared_event) {
            r.error = "MTLSharedEvent 创建失败";
            return -11;
        }

        // ── 创建 Event Listener (GCD 串行队列) ──
        dispatch_queue_t q = dispatch_queue_create("mslgs.event.listener",
                                                    DISPATCH_QUEUE_SERIAL);
        r.event_listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:q];

        r.next_signal = 1;
        r.slot_signal[0] = 0;
        r.slot_signal[1] = 0;
        r.async_initialized = true;
    }

    printf("[renderer] 异步双缓冲管线初始化完成 — MTLSharedEvent 就绪\n");
    return 0;
}

// ============================================================================
// CPU Wait: 等待 Slot 被 GPU 释放
// ============================================================================

void renderer_async_wait_slot(uint32_t slot_index) {
    InternalRenderer& r = get_renderer();
    uint64_t target = r.slot_signal[slot_index];

    // 首次使用此 Slot, 无需等待
    if (target == 0) return;

    // 已经完成
    if (r.shared_event.signaledValue >= target) return;

    // 阻塞等待: MTLSharedEvent → dispatch_semaphore
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    [r.shared_event notifyListener:r.event_listener
                           atValue:target
                             block:^(id<MTLSharedEvent> _Nonnull, uint64_t) {
        dispatch_semaphore_signal(sem);
    }];
    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
}

// ============================================================================
// 异步提交: binning + sort + rasterize 三合一 CommandBuffer
// ============================================================================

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
    AsyncRenderStats&            stats)
{
    stats = {};
    stats.success = false;

    InternalRenderer& r = get_renderer();
    if (!r.async_initialized) {
        stats.error_message = "异步管线未初始化";
        return -1;
    }

    auto t0 = std::chrono::high_resolution_clock::now();

    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)metal_get_device();
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)metal_get_command_queue();

        uint32_t width     = config.width;
        uint32_t height    = config.height;
        uint32_t tile_size = config.tile_size > 0 ? config.tile_size : 16;
        uint32_t num_tiles_x = (width  + tile_size - 1) / tile_size;
        uint32_t num_tiles_y = (height + tile_size - 1) / tile_size;
        uint32_t num_tiles   = num_tiles_x * num_tiles_y;

        // ── 准备辅助 Buffer ──
        id<MTLBuffer> buf_hot = (__bridge id<MTLBuffer>)hot_buffer.handle;
        id<MTLBuffer> buf_kv  = (__bridge id<MTLBuffer>)kv_buffer.handle;

        size_t indices_bytes = num_active * sizeof(uint32_t);
        id<MTLBuffer> buf_indices = [device newBufferWithBytes:active_indices
                                                        length:indices_bytes
                                                       options:MTLResourceStorageModeShared];

        size_t tiles_bytes = num_tiles * sizeof(uint32_t);

        // tile_offsets
        id<MTLBuffer> buf_tile_offsets = [device newBufferWithBytes:tile_offsets.data()
                                                             length:tiles_bytes
                                                            options:MTLResourceStorageModeShared];

        // tile_write_counts (原子计数器, 零初始化)
        id<MTLBuffer> buf_tile_write_counts = [device newBufferWithLength:tiles_bytes
                                                                  options:MTLResourceStorageModeShared];
        memset([buf_tile_write_counts contents], 0, tiles_bytes);

        // capped_counts (截断后计数)
        std::vector<uint32_t> capped_counts(num_tiles);
        for (uint32_t i = 0; i < num_tiles; ++i) {
            capped_counts[i] = std::min(tile_counts[i], MAX_GAUSSIANS_PER_TILE);
        }
        id<MTLBuffer> buf_capped_counts = [device newBufferWithBytes:capped_counts.data()
                                                              length:tiles_bytes
                                                             options:MTLResourceStorageModeShared];

        // tile_counts 原始值 (供光栅化 shader 读取)
        id<MTLBuffer> buf_tile_counts = [device newBufferWithBytes:tile_counts.data()
                                                            length:tiles_bytes
                                                           options:MTLResourceStorageModeShared];

        // ── RasterizeParams ──
        RasterizeParamsCPU rp;
        rp.img_width              = width;
        rp.img_height             = height;
        rp.num_tiles_x            = num_tiles_x;
        rp.num_tiles_y            = num_tiles_y;
        rp.bg_r                   = config.bg_r;
        rp.bg_g                   = config.bg_g;
        rp.bg_b                   = config.bg_b;
        rp.max_gaussians_per_tile = MAX_GAUSSIANS_PER_TILE;

        // ── 获取 Compute PSO ──
        id<MTLComputePipelineState> binPSO =
            (__bridge id<MTLComputePipelineState>)gpu_sorter_get_binning_pso();
        id<MTLComputePipelineState> sortPSO =
            (__bridge id<MTLComputePipelineState>)gpu_sorter_get_sort_pso();

        // ── 创建命令缓冲区 ──
        id<MTLCommandBuffer> cmdBuf = [queue commandBuffer];

        // ════════════════════════════════════════════════════════════════
        // Compute Pass 1: Binning (散射高斯到 KV Buffer)
        // ════════════════════════════════════════════════════════════════
        {
            id<MTLComputeCommandEncoder> enc = [cmdBuf computeCommandEncoder];
            [enc setComputePipelineState:binPSO];

            [enc setBuffer:buf_hot               offset:0 atIndex:0];  // payloads
            [enc setBytes:&proj_params           length:sizeof(ProjectionParamsCPU) atIndex:1];
            [enc setBuffer:buf_indices           offset:0 atIndex:2];  // active_indices
            [enc setBuffer:buf_tile_offsets      offset:0 atIndex:3];  // tile_offsets
            [enc setBuffer:buf_tile_write_counts offset:0 atIndex:4];  // tile_write_counts
            [enc setBuffer:buf_kv                offset:0 atIndex:5];  // kv_buffer

            NSUInteger tg_size = MIN(
                (NSUInteger)[binPSO maxTotalThreadsPerThreadgroup],
                (NSUInteger)256);
            MTLSize grid  = MTLSizeMake(num_active, 1, 1);
            MTLSize group = MTLSizeMake(tg_size, 1, 1);

            [enc dispatchThreads:grid threadsPerThreadgroup:group];
            [enc endEncoding];
        }

        // ════════════════════════════════════════════════════════════════
        // Compute Pass 2: Bitonic Sort (每 Tile 片上排序)
        // ════════════════════════════════════════════════════════════════
        {
            id<MTLComputeCommandEncoder> enc = [cmdBuf computeCommandEncoder];
            [enc setComputePipelineState:sortPSO];

            [enc setBuffer:buf_tile_offsets   offset:0 atIndex:0];
            [enc setBuffer:buf_capped_counts  offset:0 atIndex:1];
            [enc setBuffer:buf_kv             offset:0 atIndex:2];
            [enc setBytes:&num_tiles          length:sizeof(uint32_t) atIndex:3];

            NSUInteger K = MAX_GAUSSIANS_PER_TILE;
            MTLSize tg_grid = MTLSizeMake(num_tiles, 1, 1);
            MTLSize tg_size = MTLSizeMake(K, 1, 1);

            [enc dispatchThreadgroups:tg_grid threadsPerThreadgroup:tg_size];
            [enc endEncoding];
        }

        // ════════════════════════════════════════════════════════════════
        // Render Pass: Fullscreen Triangle Rasterization
        // ════════════════════════════════════════════════════════════════
        {
            id<MTLTexture> texture = ensure_slot_texture(
                device, width, height, slot_index, r);
            if (!texture) {
                stats.error_message = "Slot Texture 创建失败";
                return -2;
            }

            MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
            rpd.colorAttachments[0].texture    = texture;
            rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
            rpd.colorAttachments[0].clearColor = MTLClearColorMake(
                config.bg_r, config.bg_g, config.bg_b, 1.0);
            rpd.colorAttachments[0].storeAction = MTLStoreActionStore;

            id<MTLRenderCommandEncoder> enc =
                [cmdBuf renderCommandEncoderWithDescriptor:rpd];
            [enc setRenderPipelineState:r.pipeline];

            MTLViewport viewport;
            viewport.originX = 0;
            viewport.originY = 0;
            viewport.width   = (double)width;
            viewport.height  = (double)height;
            viewport.znear   = 0.0;
            viewport.zfar    = 1.0;
            [enc setViewport:viewport];

            // Fragment Buffer 绑定
            [enc setFragmentBuffer:buf_hot           offset:0 atIndex:0];
            [enc setFragmentBuffer:buf_tile_offsets  offset:0 atIndex:1];
            [enc setFragmentBuffer:buf_tile_counts   offset:0 atIndex:2];
            [enc setFragmentBuffer:buf_kv            offset:0 atIndex:3];
            [enc setFragmentBytes:&rp                length:sizeof(RasterizeParamsCPU) atIndex:4];

            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [enc endEncoding];
        }

        // ════════════════════════════════════════════════════════════════
        // GPU Signal: 标记此 Slot 已完成
        // ════════════════════════════════════════════════════════════════
        uint64_t sig = r.next_signal++;
        r.slot_signal[slot_index] = sig;
        [cmdBuf encodeSignalEvent:r.shared_event value:sig];

        // ── 异步提交: 不等待 GPU 完成! ──
        [cmdBuf commit];
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    stats.submit_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    stats.success = true;

    return 0;
}

// ============================================================================
// 异步读回: 等待 Slot 完成, 读取像素
// ============================================================================

int renderer_async_read_pixels(
    uint32_t              slot_index,
    uint32_t              width,
    uint32_t              height,
    std::vector<uint8_t>& rgba_out)
{
    InternalRenderer& r = get_renderer();
    if (!r.async_initialized) return -1;

    // 等待此 Slot 的 GPU 工作完成
    renderer_async_wait_slot(slot_index);

    id<MTLTexture> texture = r.slot_textures[slot_index];
    if (!texture) return -2;

    @autoreleasepool {
        size_t total_bytes = (size_t)width * height * 4;
        rgba_out.resize(total_bytes);

        MTLRegion region = MTLRegionMake2D(0, 0, width, height);
        NSUInteger bytesPerRow = (NSUInteger)width * 4;

        [texture getBytes:rgba_out.data()
              bytesPerRow:bytesPerRow
               fromRegion:region
              mipmapLevel:0];
    }

    return 0;
}

// ============================================================================
// Flush: 等待所有未完成的 GPU 工作
// ============================================================================

void renderer_async_flush() {
    InternalRenderer& r = get_renderer();
    if (!r.async_initialized) return;

    for (uint32_t s = 0; s < NUM_RENDER_SLOTS; ++s) {
        renderer_async_wait_slot(s);
    }
}

// ============================================================================
// Slot Texture 访问器 (供 MTKView blit 使用)
// ============================================================================

void* renderer_async_get_slot_texture(uint32_t slot_index) {
    InternalRenderer& r = get_renderer();
    if (slot_index >= NUM_RENDER_SLOTS) return nullptr;
    id<MTLTexture> tex = r.slot_textures[slot_index];
    return tex ? (__bridge void*)tex : nullptr;
}

// ============================================================================
// 释放异步管线资源
// ============================================================================

void renderer_async_shutdown() {
    InternalRenderer& r = get_renderer();

    // 先等待所有 GPU 工作完成
    renderer_async_flush();

    @autoreleasepool {
        r.shared_event   = nil;
        r.event_listener = nil;
        r.slot_textures[0] = nil;
        r.slot_textures[1] = nil;
    }
    r.slot_tex_w[0] = r.slot_tex_w[1] = 0;
    r.slot_tex_h[0] = r.slot_tex_h[1] = 0;
    r.next_signal    = 1;
    r.slot_signal[0] = r.slot_signal[1] = 0;
    r.async_initialized = false;

    // 释放同步渲染器
    renderer_shutdown();

    printf("[renderer] 异步双缓冲管线已释放\n");
}

}  // namespace mslgs
