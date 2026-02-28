/**
 * @file platform.h
 * @brief MSL-GS 平台检测与硬件常量抽象层
 *
 * 设计意图：
 *   将 Apple Silicon 特有的硬件参数（缓存行大小、SIMD 宽度等）封装为
 *   编译期常量与运行期查询函数，为未来跨平台迁移（x86/RISC-V）预留接口。
 *
 * 缓存行策略：
 *   - Apple M1/M2/M3/M4: SLC + L1D 缓存行 = 128 Bytes
 *   - x86 (Intel/AMD):   L1D 缓存行 = 64 Bytes
 *   - 编译期通过 MSLGS_CACHE_LINE_SIZE 宏确定对齐粒度
 *   - 运行期通过 query_cache_line_size() 验证硬件实际值
 */

#ifndef MSLGS_PLATFORM_H
#define MSLGS_PLATFORM_H

#include <cstddef>
#include <cstdint>

// ============================================================================
// 编译期平台检测
// ============================================================================

#if defined(__APPLE__) && defined(__arm64__)
    #define MSLGS_PLATFORM_APPLE_SILICON 1
    #define MSLGS_CACHE_LINE_SIZE 128
#elif defined(__x86_64__) || defined(_M_X64)
    #define MSLGS_PLATFORM_X86_64 1
    #define MSLGS_CACHE_LINE_SIZE 64
#elif defined(__aarch64__)
    #define MSLGS_PLATFORM_AARCH64_GENERIC 1
    #define MSLGS_CACHE_LINE_SIZE 64  // 保守默认值，运行期可覆盖
#else
    #define MSLGS_PLATFORM_UNKNOWN 1
    #define MSLGS_CACHE_LINE_SIZE 64
#endif

// 对齐宏：用于核心数据结构声明
#define MSLGS_ALIGNAS alignas(MSLGS_CACHE_LINE_SIZE)

namespace mslgs {

// ============================================================================
// 运行期硬件查询
// ============================================================================

/**
 * @brief 查询当前硬件的 L1 数据缓存行大小（字节）
 *
 * macOS: 通过 sysctlbyname("hw.cachelinesize") 获取
 * Linux: 通过 sysconf(_SC_LEVEL1_DCACHE_LINESIZE) 获取
 *
 * @return 缓存行大小（字节），查询失败时返回编译期默认值
 */
size_t query_cache_line_size();

/**
 * @brief 查询 CPU 物理性能核心数（P-Core）
 *
 * macOS: 通过 sysctlbyname("hw.perflevel0.physicalcpu") 获取
 * 其他平台: 返回 std::thread::hardware_concurrency()
 *
 * @return 性能核心数
 */
uint32_t query_performance_core_count();

/**
 * @brief 查询系统物理内存总量（字节）
 *
 * @return 物理内存字节数
 */
uint64_t query_physical_memory();

/**
 * @brief 验证编译期对齐常量与运行期硬件实际值是否一致
 *
 * 若不一致，打印警告信息但不终止程序（允许在异架构上降级运行）。
 *
 * @return true 若一致，false 若存在偏差
 */
bool validate_cache_line_assumption();

/**
 * @brief 打印完整的硬件平台诊断报告到 stdout
 *
 * 输出内容包括：
 *   - 编译期平台标识
 *   - 运行期缓存行大小
 *   - CPU 核心拓扑
 *   - 内存总量
 *   - 对齐验证结果
 */
void print_platform_report();

}  // namespace mslgs

#endif  // MSLGS_PLATFORM_H
