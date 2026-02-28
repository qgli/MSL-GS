/**
 * @file metal_context.mm
 * @brief Metal UMA 共享内存桥接 — Objective-C++ 实现
 *
 * 此文件是 MSL-GS 中唯一包含 Objective-C++ / Metal API 调用的源文件。
 * 所有 Metal 类型 (MTLDevice, MTLBuffer 等) 的生命周期在此管理，
 * 对外仅暴露 metal_context.h 中的纯 C++ 接口。
 *
 * ===== newBufferWithBytesNoCopy 详解 =====
 *
 *   Apple 文档要求:
 *   1. pointer 必须页对齐 (vm_page_size 的整数倍)
 *   2. length 必须页对齐
 *   3. 指定 MTLResourceStorageModeShared (UMA)
 *   4. deallocator 可为 nil (由调用者管理内存生命周期)
 *
 *   在 Apple Silicon (macOS arm64) 上:
 *   - vm_page_size = 16384 (16KB)
 *   - 我们的 aligned_alloc(128, N*128)，当 N >= 128 时:
 *     N*128 >= 16384 = PAGE_SIZE，且地址是 128 字节对齐的
 *   - glibc/libSystem 的 aligned_alloc 在 macOS 上返回的地址
 *     对于 size >= PAGE_SIZE 通常也是页对齐的
 *   - 但为安全起见，我们显式检查页对齐
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach.h>  // vm_page_size
#include <cstdio>

#include "mslgs/metal_context.h"

namespace {

// ============================================================================
// 单例上下文
// ============================================================================

struct InternalMetalContext {
    id<MTLDevice>        device  = nil;
    id<MTLCommandQueue>  queue   = nil;
    bool                 initialized = false;
    mslgs::MetalContextInfo info = {};
};

InternalMetalContext& get_ctx() {
    static InternalMetalContext ctx;
    return ctx;
}

}  // anonymous namespace

namespace mslgs {

// ============================================================================
// 初始化
// ============================================================================

MetalContextInfo metal_init() {
    InternalMetalContext& ctx = get_ctx();

    if (ctx.initialized) {
        return ctx.info;
    }

    @autoreleasepool {
        // --- 创建 Metal Device ---
        ctx.device = MTLCreateSystemDefaultDevice();
        if (!ctx.device) {
            ctx.info.success = false;
            ctx.info.error_message = "MTLCreateSystemDefaultDevice() 返回 nil — 无 Metal 支持的 GPU";
            return ctx.info;
        }

        // --- 创建 Command Queue ---
        ctx.queue = [ctx.device newCommandQueue];
        if (!ctx.queue) {
            ctx.info.success = false;
            ctx.info.error_message = "newCommandQueue 失败";
            return ctx.info;
        }

        // --- 收集设备信息 ---
        ctx.info.success = true;
        ctx.info.device_name = [[ctx.device name] UTF8String];
        ctx.info.recommended_working_set_size = [ctx.device recommendedMaxWorkingSetSize];
        ctx.info.max_threads_per_threadgroup = (uint32_t)[ctx.device maxThreadsPerThreadgroup].width;
        ctx.info.page_size = (size_t)vm_page_size;

        ctx.initialized = true;
    }

    return ctx.info;
}

bool metal_is_initialized() {
    return get_ctx().initialized;
}

void* metal_get_device() {
    return (__bridge void*)get_ctx().device;
}

void* metal_get_command_queue() {
    return (__bridge void*)get_ctx().queue;
}

// ============================================================================
// UMA Buffer 创建
// ============================================================================

int metal_bind_hot_payload(GaussianHotPayload* payload, size_t count,
                           MetalBuffer& out_buf) {
    if (!payload || count == 0) return -1;

    InternalMetalContext& ctx = get_ctx();
    if (!ctx.initialized) return -2;

    size_t total_bytes = count * sizeof(GaussianHotPayload);
    uintptr_t addr = reinterpret_cast<uintptr_t>(payload);
    size_t page_sz = (size_t)vm_page_size;

    @autoreleasepool {
        id<MTLBuffer> mtl_buf = nil;

        // 检查是否满足 newBufferWithBytesNoCopy 的页对齐要求
        bool addr_page_aligned = (addr % page_sz) == 0;
        bool size_page_aligned = (total_bytes % page_sz) == 0;

        if (addr_page_aligned && size_page_aligned) {
            // ===== 零拷贝路径 =====
            mtl_buf = [ctx.device newBufferWithBytesNoCopy:payload
                                                   length:total_bytes
                                                  options:MTLResourceStorageModeShared
                                              deallocator:nil];
            if (mtl_buf) {
                out_buf.handle = (__bridge_retained void*)mtl_buf;
                out_buf.contents = payload;  // 原始指针，零拷贝证明
                out_buf.length = total_bytes;
                out_buf.is_no_copy = true;

                // 验证: Metal 返回的 contents 必须等于我们的原始指针
                void* mtl_contents = [mtl_buf contents];
                if (mtl_contents != payload) {
                    // 这不应该发生，但防御性编程
                    fprintf(stderr, "[MSL-GS] 警告: newBufferWithBytesNoCopy 的 contents "
                            "(%p) != 原始指针 (%p)\n", mtl_contents, (void*)payload);
                }

                return 0;
            }
            // NoCopy 失败，回退
            fprintf(stderr, "[MSL-GS] newBufferWithBytesNoCopy 失败 (addr=%p, len=%zu), "
                    "回退到拷贝模式\n", (void*)payload, total_bytes);
        }

        // ===== 回退到拷贝模式 =====
        mtl_buf = [ctx.device newBufferWithBytes:payload
                                          length:total_bytes
                                         options:MTLResourceStorageModeShared];
        if (!mtl_buf) return -3;

        out_buf.handle = (__bridge_retained void*)mtl_buf;
        out_buf.contents = [mtl_buf contents];
        out_buf.length = total_bytes;
        out_buf.is_no_copy = false;
    }

    return 0;
}

int metal_create_buffer(size_t size_bytes, MetalBuffer& out_buf) {
    if (size_bytes == 0) return -1;

    InternalMetalContext& ctx = get_ctx();
    if (!ctx.initialized) return -2;

    @autoreleasepool {
        id<MTLBuffer> mtl_buf = [ctx.device newBufferWithLength:size_bytes
                                                        options:MTLResourceStorageModeShared];
        if (!mtl_buf) return -3;

        out_buf.handle = (__bridge_retained void*)mtl_buf;
        out_buf.contents = [mtl_buf contents];
        out_buf.length = size_bytes;
        out_buf.is_no_copy = false;
    }

    return 0;
}

void metal_release_buffer(MetalBuffer& buf) {
    if (buf.handle) {
        @autoreleasepool {
            // __bridge_transfer 将所有权从 void* 转回 ARC，触发 release
            id<MTLBuffer> mtl_buf = (__bridge_transfer id<MTLBuffer>)buf.handle;
            (void)mtl_buf;  // ARC 在作用域结束时释放
        }
    }
    buf.handle = nullptr;
    buf.contents = nullptr;
    buf.length = 0;
    buf.is_no_copy = false;
}

// ============================================================================
// 调试打印
// ============================================================================

void metal_print_info() {
    MetalContextInfo info = metal_init();

    printf("=== MSL-GS Metal Context ===\n");
    if (!info.success) {
        printf("  初始化失败: %s\n", info.error_message.c_str());
        return;
    }
    printf("  设备名称:           %s\n", info.device_name.c_str());
    printf("  推荐工作集大小:     %llu MB\n",
           (unsigned long long)(info.recommended_working_set_size / (1024 * 1024)));
    printf("  最大线程/线程组:    %u\n", info.max_threads_per_threadgroup);
    printf("  系统页大小:         %zu bytes\n", info.page_size);
    printf("============================\n");
}

}  // namespace mslgs
