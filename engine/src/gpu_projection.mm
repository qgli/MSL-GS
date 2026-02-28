/**
 * @file gpu_projection.mm
 * @brief GPU 投影管线 — Objective-C++ 实现
 *
 * 负责:
 *   1. 编译 projection.metal → Compute Pipeline State
 *   2. 创建 Command Buffer, Compute Encoder
 *   3. 绑定 Buffer (hot payloads, active_indices, params, tile_counts)
 *   4. Dispatch threads (1D grid, each thread = 1 gaussian)
 *   5. 等待 GPU 完成, 回读 tile_counts
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <chrono>
#include <cstdio>
#include <cstring>

#include "mslgs/gpu_projection.h"

namespace {

// ============================================================================
// 内部状态
// ============================================================================

struct InternalGPUProjection {
    id<MTLComputePipelineState> pipeline = nil;
    id<MTLLibrary>              library  = nil;
    bool initialized = false;
    std::string error;
};

InternalGPUProjection& get_proj() {
    static InternalGPUProjection proj;
    return proj;
}

}  // anonymous namespace

namespace mslgs {

// ============================================================================
// 初始化: 编译 Metal Shader → Pipeline State
// ============================================================================

int gpu_projection_init(const char* shader_path) {
    InternalGPUProjection& proj = get_proj();
    if (proj.initialized) return 0;

    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)metal_get_device();
        if (!device) {
            proj.error = "Metal device not initialized";
            return -1;
        }

        NSError* error = nil;

        // 尝试加载 .metallib 或 .metal 源文件
        NSString* path = [NSString stringWithUTF8String:shader_path];

        if ([path hasSuffix:@".metallib"]) {
            // 预编译的 metallib
            NSURL* url = [NSURL fileURLWithPath:path];
            proj.library = [device newLibraryWithURL:url error:&error];
        } else {
            // 从源文件编译
            NSString* source = [NSString stringWithContentsOfFile:path
                                                         encoding:NSUTF8StringEncoding
                                                            error:&error];
            if (!source) {
                proj.error = "Cannot read shader source: ";
                proj.error += [[error localizedDescription] UTF8String];
                return -2;
            }

            // 设置 include 路径 — shaders/ 目录（common.h 所在）
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            // Metal 源文件编译时通过 header search path 引入 common.h
            // 由于 common.h 与 projection.metal 在同一目录, #include "common.h" 可直接用
            // 但需要设置 preprocessor macros 或 include path
            // 使用 NSBundle 或直接拼接路径
            NSString* dir = [path stringByDeletingLastPathComponent];

            // 在 Metal 编译选项中没有直接的 include path 设置
            // 替代方案: 将 common.h 的内容内联到源文件前
            NSString* commonPath = [dir stringByAppendingPathComponent:@"common.h"];
            NSString* commonSrc = [NSString stringWithContentsOfFile:commonPath
                                                            encoding:NSUTF8StringEncoding
                                                               error:&error];
            if (!commonSrc) {
                proj.error = "Cannot read common.h: ";
                proj.error += [[error localizedDescription] UTF8String];
                return -2;
            }

            // 替换 #include "common.h" 为实际内容
            NSString* combined = [source stringByReplacingOccurrencesOfString:@"#include \"common.h\""
                                                                  withString:commonSrc];

            proj.library = [device newLibraryWithSource:combined
                                                options:opts
                                                  error:&error];
        }

        if (!proj.library) {
            proj.error = "Metal library creation failed: ";
            if (error) {
                proj.error += [[error localizedDescription] UTF8String];
            }
            return -3;
        }

        // 获取 kernel 函数
        id<MTLFunction> func = [proj.library newFunctionWithName:@"projection_and_binning"];
        if (!func) {
            proj.error = "Kernel 'projection_and_binning' not found in library";
            return -4;
        }

        // 创建 Compute Pipeline State
        proj.pipeline = [device newComputePipelineStateWithFunction:func error:&error];
        if (!proj.pipeline) {
            proj.error = "Pipeline state creation failed: ";
            if (error) {
                proj.error += [[error localizedDescription] UTF8String];
            }
            return -5;
        }

        proj.initialized = true;
    }

    return 0;
}

bool gpu_projection_is_initialized() {
    return get_proj().initialized;
}

// ============================================================================
// 核心投影调度
// ============================================================================

int gpu_project_gaussians(
    GaussianHotPayload*        hot,
    MetalBuffer&               hot_buffer,
    const uint32_t*            active_indices,
    uint32_t                   num_active,
    const ProjectionParamsCPU& params,
    std::vector<uint32_t>&     tile_counts_out,
    GPUProjectionStats&        stats)
{
    stats.success = false;
    stats.num_projected = num_active;

    InternalGPUProjection& proj = get_proj();
    if (!proj.initialized) {
        stats.error_message = "GPU projection pipeline not initialized";
        return -1;
    }

    if (num_active == 0) {
        stats.success = true;
        stats.elapsed_ms = 0;
        return 0;
    }

    uint32_t num_tiles = params.num_tiles_x * params.num_tiles_y;
    stats.num_tiles = num_tiles;

    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)metal_get_device();
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)metal_get_command_queue();

        // ── Buffer 0: HotPayload (already bound as MTLBuffer) ──
        id<MTLBuffer> buf_hot = (__bridge id<MTLBuffer>)hot_buffer.handle;

        // ── Buffer 2: active_indices ──
        size_t indices_bytes = num_active * sizeof(uint32_t);
        id<MTLBuffer> buf_indices = [device newBufferWithBytes:active_indices
                                                        length:indices_bytes
                                                       options:MTLResourceStorageModeShared];

        // ── Buffer 3: tile_counts (零初始化) ──
        size_t tile_bytes = num_tiles * sizeof(uint32_t);
        id<MTLBuffer> buf_tiles = [device newBufferWithLength:tile_bytes
                                                      options:MTLResourceStorageModeShared];
        memset([buf_tiles contents], 0, tile_bytes);

        // ── 创建 Command Buffer + Compute Encoder ──
        id<MTLCommandBuffer> cmdBuf = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [cmdBuf computeCommandEncoder];

        [encoder setComputePipelineState:proj.pipeline];

        // Buffer bindings:
        //   0: payloads (read)
        //   1: params (constant)
        //   2: active_indices
        //   3: tile_counts
        //   4: payloads_out (write) — same buffer as 0 for UMA in-place update
        [encoder setBuffer:buf_hot    offset:0 atIndex:0];
        [encoder setBytes:&params     length:sizeof(ProjectionParamsCPU) atIndex:1];
        [encoder setBuffer:buf_indices offset:0 atIndex:2];
        [encoder setBuffer:buf_tiles  offset:0 atIndex:3];
        [encoder setBuffer:buf_hot    offset:0 atIndex:4];  // same buffer, writable

        // ── Dispatch ──
        NSUInteger threadgroup_size = MIN((NSUInteger)[proj.pipeline maxTotalThreadsPerThreadgroup],
                                          (NSUInteger)256);
        MTLSize grid = MTLSizeMake(num_active, 1, 1);
        MTLSize group = MTLSizeMake(threadgroup_size, 1, 1);

        [encoder dispatchThreads:grid threadsPerThreadgroup:group];
        [encoder endEncoding];

        // ── 计时: GPU 提交到完成 ──
        auto t0 = std::chrono::high_resolution_clock::now();
        [cmdBuf commit];
        [cmdBuf waitUntilCompleted];
        auto t1 = std::chrono::high_resolution_clock::now();

        stats.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        // 检查 GPU error
        if ([cmdBuf error]) {
            stats.error_message = [[[cmdBuf error] localizedDescription] UTF8String];
            return -6;
        }

        // ── 回读 tile_counts ──
        tile_counts_out.resize(num_tiles);
        memcpy(tile_counts_out.data(), [buf_tiles contents], tile_bytes);

        // ── 对非零拷贝 buffer: 将 GPU 写入同步回原始 hot 数组 ──
        if (!hot_buffer.is_no_copy) {
            // GPU 写在 Metal buffer 副本上, 需回写 GPU 写区 (conic/mean2d/radius/depth)
            const uint8_t* src = (const uint8_t*)[buf_hot contents];
            uint8_t* dst = (uint8_t*)hot;
            for (uint32_t t = 0; t < num_active; ++t) {
                uint32_t idx = active_indices[t];
                size_t off = (size_t)idx * sizeof(GaussianHotPayload);
                // GPU 写区: offset 52..79 (conic 12B + mean2d 8B + radius 4B + depth 4B = 28B)
                memcpy(dst + off + 52, src + off + 52, 28);
            }
        }

        stats.success = true;
    }

    return 0;
}

// ============================================================================
// 关闭
// ============================================================================

void gpu_projection_shutdown() {
    InternalGPUProjection& proj = get_proj();
    @autoreleasepool {
        proj.pipeline = nil;
        proj.library = nil;
    }
    proj.initialized = false;
    proj.error.clear();
}

}  // namespace mslgs
