/**
 * @file metal_context.h
 * @brief Metal UMA 共享内存桥接 — 纯 C++ 接口
 *
 * 此头文件定义了 MSL-GS 引擎与 Apple Metal API 之间的零拷贝桥接接口。
 * 所有 Objective-C++ / Metal 细节被完全封装于 metal_context.mm 中，
 * 核心逻辑层仅看到此纯 C++ 头文件。
 *
 * ===== 零拷贝内存策略 =====
 *
 *   利用 newBufferWithBytesNoCopy + MTLResourceStorageModeShared，
 *   将 aligned_alloc(128, ...) 分配的 HotPayload 内存直接绑定为
 *   Metal 可见的 GPU Buffer，不发生任何数据拷贝。
 *
 *   关键前置条件：
 *   - 内存必须页对齐（PAGE_SIZE 的整数倍，通常 16384 bytes）
 *   - 对于 newBufferWithBytesNoCopy，length 必须也页对齐
 *   - aligned_alloc(128, N*128) 在 N >= 128 时自动满足页对齐
 *     （128 * 128 = 16384 = PAGE_SIZE）
 *   - 小场景回退到 newBufferWithBytes 常规方式
 *
 * ===== 封装原则 =====
 *
 *   - metal_context.h: 纯 C++17 接口（无 @interface、无 id<>、无 ObjC 类型）
 *   - metal_context.mm: Objective-C++ 实现（仅此文件 #import Metal headers）
 *   - 通过 opaque pointer (void*) 传递 Metal 对象引用
 */

#ifndef MSLGS_METAL_CONTEXT_H
#define MSLGS_METAL_CONTEXT_H

#include "types.h"
#include <cstddef>
#include <cstdint>
#include <string>

namespace mslgs {

// ============================================================================
// MetalBuffer — 对 MTLBuffer 的轻量封装
// ============================================================================

/**
 * @brief 不透明 Metal Buffer 句柄
 *
 * 内部持有 id<MTLBuffer> 的 ARC 引用。
 * 通过 metal_context API 创建和释放。
 */
struct MetalBuffer {
    void*    handle;         ///< id<MTLBuffer> as void* (opaque)
    void*    contents;       ///< [buffer contents] — CPU 侧可见指针
    size_t   length;         ///< Buffer 长度 (bytes)
    bool     is_no_copy;     ///< true = newBufferWithBytesNoCopy 零拷贝模式
};

// ============================================================================
// MetalContext — Metal 设备/队列的全生命周期管理
// ============================================================================

/**
 * @brief Metal 上下文初始化结果
 */
struct MetalContextInfo {
    bool     success;
    std::string device_name;
    uint64_t recommended_working_set_size;  ///< bytes
    uint32_t max_threads_per_threadgroup;
    size_t   page_size;                     ///< 系统页大小 (通常 16384)
    std::string error_message;
};

/**
 * @brief 初始化 Metal 设备和命令队列
 *
 * 单例模式：仅首次调用执行实际初始化，后续调用返回缓存结果。
 * 线程安全（依赖 static 局部变量的 C++11 保证）。
 *
 * @return 初始化结果信息
 */
MetalContextInfo metal_init();

/**
 * @brief 查询 Metal 是否已成功初始化
 */
bool metal_is_initialized();

/**
 * @brief 获取底层 MTLDevice 指针 (as void*)
 *
 * 仅供内部 Objective-C++ 代码使用。
 */
void* metal_get_device();

/**
 * @brief 获取底层 MTLCommandQueue 指针 (as void*)
 */
void* metal_get_command_queue();

// ============================================================================
// UMA Buffer 创建 API
// ============================================================================

/**
 * @brief 将 HotPayload 数组零拷贝绑定为 Metal Buffer
 *
 * 策略:
 *   1. 计算总字节数 = count * sizeof(GaussianHotPayload)
 *   2. 如果内存地址和总长度都是 PAGE_SIZE 的整数倍：
 *      → newBufferWithBytesNoCopy (真零拷贝)
 *   3. 否则:
 *      → newBufferWithBytes (回退拷贝模式)
 *
 * 两种模式都使用 MTLResourceStorageModeShared（UMA 共享内存）。
 *
 * @param payload  aligned_alloc 分配的 HotPayload 数组
 * @param count    图元数量
 * @param out_buf  输出的 Metal Buffer 句柄
 * @return 0 成功, <0 失败
 */
int metal_bind_hot_payload(GaussianHotPayload* payload, size_t count,
                           MetalBuffer& out_buf);

/**
 * @brief 创建一个新的 MTLBuffer（MTLStorageModeShared）
 *
 * @param size_bytes 所需字节数
 * @param out_buf    输出 Buffer 句柄
 * @return 0 成功, <0 失败
 */
int metal_create_buffer(size_t size_bytes, MetalBuffer& out_buf);

/**
 * @brief 释放 Metal Buffer
 *
 * 对于零拷贝 Buffer，仅释放 MTLBuffer 引用，不释放底层内存。
 * 底层 HotPayload 内存的生命周期由调用者管理（free_scene）。
 *
 * @param buf 要释放的 Buffer
 */
void metal_release_buffer(MetalBuffer& buf);

/**
 * @brief 打印 Metal 上下文信息（调试用）
 */
void metal_print_info();

}  // namespace mslgs

#endif  // MSLGS_METAL_CONTEXT_H
