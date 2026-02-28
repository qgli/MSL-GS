/**
 * @file gpu_sorter.mm
 * @brief GPU 片上排序管线 — Objective-C++ 实现
 *
 * 负责:
 *   1. 编译 binning.metal + bitonic_sort.metal → Compute Pipeline State
 *   2. CPU 独占前缀和: tile_counts → tile_offsets, 分配 KV Buffer
 *   3. GPU 分发 (binning): 散射 (depth, index) 到 KV Buffer
 *   4. GPU 双调排序: 每 Tile 片上前到后排序
 *
 * 全部 Metal 对象通过 ARC 管理 (-fobjc-arc)。
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <algorithm>

#include "mslgs/gpu_sorter.h"

namespace {

// ============================================================================
// 内部状态
// ============================================================================

struct InternalGPUSorter {
    id<MTLComputePipelineState> binning_pipeline = nil;
    id<MTLComputePipelineState> sort_pipeline    = nil;
    id<MTLLibrary>              binning_library  = nil;
    id<MTLLibrary>              sort_library     = nil;
    bool initialized = false;
    std::string error;
};

InternalGPUSorter& get_sorter() {
    static InternalGPUSorter s;
    return s;
}

// ============================================================================
// 辅助: 编译单个 Metal Shader → Library + Pipeline State
// ============================================================================

static int compile_shader(
    id<MTLDevice>                         device,
    const char*                           shader_path,
    const char*                           kernel_name,
    __strong id<MTLLibrary>&              out_library,
    __strong id<MTLComputePipelineState>& out_pipeline,
    std::string&                          error_out)
{
    @autoreleasepool {
        NSError* error = nil;
        NSString* path = [NSString stringWithUTF8String:shader_path];

        NSString* source = [NSString stringWithContentsOfFile:path
                                                     encoding:NSUTF8StringEncoding
                                                        error:&error];
        if (!source) {
            error_out = "无法读取 shader 源文件: ";
            error_out += [[error localizedDescription] UTF8String];
            return -1;
        }

        // 内联替换 #include "common.h" 为实际内容
        NSString* dir = [path stringByDeletingLastPathComponent];
        NSString* commonPath = [dir stringByAppendingPathComponent:@"common.h"];
        NSString* commonSrc = [NSString stringWithContentsOfFile:commonPath
                                                        encoding:NSUTF8StringEncoding
                                                           error:&error];
        if (!commonSrc) {
            error_out = "无法读取 common.h: ";
            error_out += [[error localizedDescription] UTF8String];
            return -2;
        }

        NSString* combined = [source stringByReplacingOccurrencesOfString:@"#include \"common.h\""
                                                              withString:commonSrc];

        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        out_library = [device newLibraryWithSource:combined options:opts error:&error];
        if (!out_library) {
            error_out = "Metal library 编译失败: ";
            if (error) error_out += [[error localizedDescription] UTF8String];
            return -3;
        }

        NSString* funcName = [NSString stringWithUTF8String:kernel_name];
        id<MTLFunction> func = [out_library newFunctionWithName:funcName];
        if (!func) {
            error_out = "未找到 kernel 函数: ";
            error_out += kernel_name;
            return -4;
        }

        out_pipeline = [device newComputePipelineStateWithFunction:func error:&error];
        if (!out_pipeline) {
            error_out = "Pipeline State 创建失败: ";
            if (error) error_out += [[error localizedDescription] UTF8String];
            return -5;
        }
    }
    return 0;
}

}  // anonymous namespace

namespace mslgs {

// ============================================================================
// 初始化: 编译两个 Metal Shader
// ============================================================================

int gpu_sorter_init(const char* binning_shader_path,
                    const char* sort_shader_path)
{
    InternalGPUSorter& s = get_sorter();
    if (s.initialized) return 0;

    id<MTLDevice> device = (__bridge id<MTLDevice>)metal_get_device();
    if (!device) {
        s.error = "Metal 设备未初始化";
        return -1;
    }

    int ret = compile_shader(device, binning_shader_path, "tile_binning",
                             s.binning_library, s.binning_pipeline, s.error);
    if (ret != 0) return ret;

    ret = compile_shader(device, sort_shader_path, "bitonic_sort_tiles",
                         s.sort_library, s.sort_pipeline, s.error);
    if (ret != 0) return ret;

    s.initialized = true;
    return 0;
}

bool gpu_sorter_is_initialized() {
    return get_sorter().initialized;
}

// ============================================================================
// CPU 独占前缀和 (Exclusive Prefix Sum)
// ============================================================================

uint32_t cpu_prefix_sum_exclusive(
    const std::vector<uint32_t>& tile_counts,
    std::vector<uint32_t>&       tile_offsets)
{
    size_t n = tile_counts.size();
    tile_offsets.resize(n);
    uint32_t sum = 0;
    for (size_t i = 0; i < n; ++i) {
        tile_offsets[i] = sum;
        // 截断: 每 tile 最多 K 个高斯
        sum += std::min(tile_counts[i], MAX_GAUSSIANS_PER_TILE);
    }
    return sum;  // total_intersections
}

// ============================================================================
// 完整排序管线: 前缀和 → GPU 分发 → GPU 双调排序
// ============================================================================

int gpu_sort_tiles(
    GaussianHotPayload*          hot,
    MetalBuffer&                 hot_buffer,
    const uint32_t*              active_indices,
    uint32_t                     num_active,
    const ProjectionParamsCPU&   params,
    const std::vector<uint32_t>& tile_counts,
    std::vector<uint32_t>&       tile_offsets_out,
    MetalBuffer&                 kv_buffer_out,
    GPUSorterStats&              stats)
{
    stats = {};
    stats.success = false;

    InternalGPUSorter& s = get_sorter();
    if (!s.initialized) {
        stats.error_message = "排序管线未初始化";
        return -1;
    }

    uint32_t num_tiles = params.num_tiles_x * params.num_tiles_y;

    // ════════════════════════════════════════════════════════════════════
    // 阶段 1: CPU 独占前缀和 + 统计
    // ════════════════════════════════════════════════════════════════════

    auto t0 = std::chrono::high_resolution_clock::now();

    // 截断后计数, 用于排序 kernel
    std::vector<uint32_t> capped_counts(num_tiles);
    uint32_t max_per_tile = 0;
    uint32_t truncated_tiles = 0;
    for (uint32_t i = 0; i < num_tiles; ++i) {
        uint32_t c = tile_counts[i];
        if (c > max_per_tile) max_per_tile = c;
        if (c > MAX_GAUSSIANS_PER_TILE) {
            ++truncated_tiles;
            c = MAX_GAUSSIANS_PER_TILE;
        }
        capped_counts[i] = c;
    }

    uint32_t total_intersections = cpu_prefix_sum_exclusive(tile_counts, tile_offsets_out);

    stats.total_intersections = total_intersections;
    stats.max_per_tile = max_per_tile;
    stats.truncated_tiles = truncated_tiles;

    auto t1 = std::chrono::high_resolution_clock::now();
    stats.prefix_sum_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (total_intersections == 0) {
        stats.success = true;
        stats.binning_ms = 0;
        stats.sort_ms = 0;
        stats.total_ms = stats.prefix_sum_ms;
        return 0;
    }

    // ════════════════════════════════════════════════════════════════════
    // KV Buffer 分配: total_intersections × sizeof(TileSortEntry) = 8B
    // ════════════════════════════════════════════════════════════════════

    size_t kv_bytes = (size_t)total_intersections * 8;  // TileSortEntry = {float, uint32_t} = 8B
    int ret = metal_create_buffer(kv_bytes, kv_buffer_out);
    if (ret != 0) {
        stats.error_message = "KV Buffer 分配失败 (需要 " +
                              std::to_string(kv_bytes / 1024 / 1024) + " MB)";
        return -2;
    }

    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)metal_get_device();
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)metal_get_command_queue();

        id<MTLBuffer> buf_hot = (__bridge id<MTLBuffer>)hot_buffer.handle;
        id<MTLBuffer> buf_kv  = (__bridge id<MTLBuffer>)kv_buffer_out.handle;

        // ── 辅助 Buffer ──
        size_t indices_bytes = num_active * sizeof(uint32_t);
        id<MTLBuffer> buf_indices = [device newBufferWithBytes:active_indices
                                                        length:indices_bytes
                                                       options:MTLResourceStorageModeShared];

        size_t tiles_bytes = num_tiles * sizeof(uint32_t);

        // tile_offsets (前缀和结果)
        id<MTLBuffer> buf_tile_offsets = [device newBufferWithBytes:tile_offsets_out.data()
                                                             length:tiles_bytes
                                                            options:MTLResourceStorageModeShared];

        // tile_write_counts (原子计数器, 零初始化)
        id<MTLBuffer> buf_tile_write_counts = [device newBufferWithLength:tiles_bytes
                                                                  options:MTLResourceStorageModeShared];
        memset([buf_tile_write_counts contents], 0, tiles_bytes);

        // capped_counts (截断后计数, 供排序 kernel 使用)
        id<MTLBuffer> buf_capped_counts = [device newBufferWithBytes:capped_counts.data()
                                                              length:tiles_bytes
                                                             options:MTLResourceStorageModeShared];

        // ════════════════════════════════════════════════════════════════
        // 阶段 2: GPU 空间分发 (binning)
        // ════════════════════════════════════════════════════════════════
        {
            id<MTLCommandBuffer> cmdBuf = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmdBuf computeCommandEncoder];

            [enc setComputePipelineState:s.binning_pipeline];

            [enc setBuffer:buf_hot               offset:0 atIndex:0];  // payloads
            [enc setBytes:&params                length:sizeof(ProjectionParamsCPU) atIndex:1];
            [enc setBuffer:buf_indices           offset:0 atIndex:2];  // active_indices
            [enc setBuffer:buf_tile_offsets      offset:0 atIndex:3];  // tile_offsets
            [enc setBuffer:buf_tile_write_counts offset:0 atIndex:4];  // tile_write_counts
            [enc setBuffer:buf_kv                offset:0 atIndex:5];  // kv_buffer

            NSUInteger tg_size = MIN(
                (NSUInteger)[s.binning_pipeline maxTotalThreadsPerThreadgroup],
                (NSUInteger)256);
            MTLSize grid  = MTLSizeMake(num_active, 1, 1);
            MTLSize group = MTLSizeMake(tg_size, 1, 1);

            [enc dispatchThreads:grid threadsPerThreadgroup:group];
            [enc endEncoding];

            auto tb0 = std::chrono::high_resolution_clock::now();
            [cmdBuf commit];
            [cmdBuf waitUntilCompleted];
            auto tb1 = std::chrono::high_resolution_clock::now();

            stats.binning_ms = std::chrono::duration<double, std::milli>(tb1 - tb0).count();

            if ([cmdBuf error]) {
                stats.error_message = "GPU 分发阶段错误: ";
                stats.error_message += [[[cmdBuf error] localizedDescription] UTF8String];
                metal_release_buffer(kv_buffer_out);
                return -3;
            }
        }

        // ════════════════════════════════════════════════════════════════
        // 阶段 3: GPU 片上双调排序
        // ════════════════════════════════════════════════════════════════
        {
            id<MTLCommandBuffer> cmdBuf = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmdBuf computeCommandEncoder];

            [enc setComputePipelineState:s.sort_pipeline];

            [enc setBuffer:buf_tile_offsets   offset:0 atIndex:0];  // tile_offsets
            [enc setBuffer:buf_capped_counts  offset:0 atIndex:1];  // tile_counts (capped)
            [enc setBuffer:buf_kv             offset:0 atIndex:2];  // kv_buffer (就地排序)
            [enc setBytes:&num_tiles          length:sizeof(uint32_t) atIndex:3];

            // 每 Tile 一个 Threadgroup, 每 Threadgroup K 个线程
            NSUInteger K = MAX_GAUSSIANS_PER_TILE;  // 1024
            MTLSize tg_grid = MTLSizeMake(num_tiles, 1, 1);
            MTLSize tg_size = MTLSizeMake(K, 1, 1);

            [enc dispatchThreadgroups:tg_grid threadsPerThreadgroup:tg_size];
            [enc endEncoding];

            auto ts0 = std::chrono::high_resolution_clock::now();
            [cmdBuf commit];
            [cmdBuf waitUntilCompleted];
            auto ts1 = std::chrono::high_resolution_clock::now();

            stats.sort_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();

            if ([cmdBuf error]) {
                stats.error_message = "GPU 排序阶段错误: ";
                stats.error_message += [[[cmdBuf error] localizedDescription] UTF8String];
                metal_release_buffer(kv_buffer_out);
                return -4;
            }
        }

        auto t_end = std::chrono::high_resolution_clock::now();
        stats.total_ms = std::chrono::duration<double, std::milli>(t_end - t0).count();
        stats.success = true;
    }

    return 0;
}

// ============================================================================
// 释放
// ============================================================================

void gpu_sorter_shutdown() {
    InternalGPUSorter& s = get_sorter();
    @autoreleasepool {
        s.binning_pipeline = nil;
        s.sort_pipeline    = nil;
        s.binning_library  = nil;
        s.sort_library     = nil;
    }
    s.initialized = false;
    s.error.clear();
}

// ============================================================================
// Pipeline State 访问器 (Step 6.2)
// ============================================================================

void* gpu_sorter_get_binning_pso() {
    InternalGPUSorter& s = get_sorter();
    if (!s.initialized) return nullptr;
    return (__bridge void*)s.binning_pipeline;
}

void* gpu_sorter_get_sort_pso() {
    InternalGPUSorter& s = get_sorter();
    if (!s.initialized) return nullptr;
    return (__bridge void*)s.sort_pipeline;
}

}  // namespace mslgs
