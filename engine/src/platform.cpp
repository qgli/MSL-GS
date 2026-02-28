/**
 * @file platform.cpp
 * @brief MSL-GS 平台检测实现
 *
 * 通过操作系统 API 查询 CPU 缓存行大小、核心拓扑、物理内存等硬件参数。
 * macOS 使用 sysctl；Linux 使用 sysconf；其他平台退化为编译期默认值。
 */

#include "mslgs/platform.h"
#include <cstdio>
#include <thread>

#if defined(__APPLE__)
    #include <sys/sysctl.h>
#elif defined(__linux__)
    #include <unistd.h>
#endif

namespace mslgs {

// ----------------------------------------------------------------------------
// sysctl 辅助函数（macOS 专用）
// ----------------------------------------------------------------------------
#if defined(__APPLE__)

static size_t sysctl_get_size(const char* name, size_t fallback) {
    size_t value = 0;
    size_t len = sizeof(value);
    if (sysctlbyname(name, &value, &len, nullptr, 0) == 0) {
        return value;
    }
    return fallback;
}

static uint64_t sysctl_get_u64(const char* name, uint64_t fallback) {
    uint64_t value = 0;
    size_t len = sizeof(value);
    if (sysctlbyname(name, &value, &len, nullptr, 0) == 0) {
        return value;
    }
    return fallback;
}

#endif  // __APPLE__

// ----------------------------------------------------------------------------
// 公共 API 实现
// ----------------------------------------------------------------------------

size_t query_cache_line_size() {
#if defined(__APPLE__)
    return sysctl_get_size("hw.cachelinesize", MSLGS_CACHE_LINE_SIZE);
#elif defined(__linux__)
    long val = sysconf(_SC_LEVEL1_DCACHE_LINESIZE);
    return (val > 0) ? static_cast<size_t>(val) : MSLGS_CACHE_LINE_SIZE;
#else
    return MSLGS_CACHE_LINE_SIZE;
#endif
}

uint32_t query_performance_core_count() {
#if defined(__APPLE__)
    // Apple Silicon 区分性能核（P-Core）与效率核（E-Core）
    // perflevel0 = P-Core（Firestorm/Avalanche/Everest）
    size_t p_cores = sysctl_get_size("hw.perflevel0.physicalcpu", 0);
    if (p_cores > 0) return static_cast<uint32_t>(p_cores);
    // 退化到总核心数
    return static_cast<uint32_t>(sysctl_get_size("hw.physicalcpu", 
                                 std::thread::hardware_concurrency()));
#else
    return std::thread::hardware_concurrency();
#endif
}

uint64_t query_physical_memory() {
#if defined(__APPLE__)
    return sysctl_get_u64("hw.memsize", 0);
#elif defined(__linux__)
    long pages = sysconf(_SC_PHYS_PAGES);
    long page_size = sysconf(_SC_PAGESIZE);
    if (pages > 0 && page_size > 0) {
        return static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_size);
    }
    return 0;
#else
    return 0;
#endif
}

bool validate_cache_line_assumption() {
    size_t hw_line = query_cache_line_size();
    if (hw_line != MSLGS_CACHE_LINE_SIZE) {
        fprintf(stderr,
            "[MSL-GS 警告] 编译期缓存行假设 (%d 字节) 与硬件实际值 (%zu 字节) 不一致！\n"
            "  数据结构对齐可能非最优，建议以 -DMSLGS_CACHE_LINE_SIZE=%zu 重新编译。\n",
            MSLGS_CACHE_LINE_SIZE, hw_line, hw_line);
        return false;
    }
    return true;
}

void print_platform_report() {
    printf("╔══════════════════════════════════════════════════════════╗\n");
    printf("║           MSL-GS 平台诊断报告 (Platform Report)        ║\n");
    printf("╠══════════════════════════════════════════════════════════╣\n");

    // 编译期标识
    printf("║ 编译期平台:  ");
#if MSLGS_PLATFORM_APPLE_SILICON
    printf("Apple Silicon (arm64)                    ║\n");
#elif MSLGS_PLATFORM_X86_64
    printf("x86_64                                   ║\n");
#elif MSLGS_PLATFORM_AARCH64_GENERIC
    printf("AArch64 (Generic)                        ║\n");
#else
    printf("Unknown                                  ║\n");
#endif

    printf("║ 编译期缓存行: %3d 字节                                  ║\n",
           MSLGS_CACHE_LINE_SIZE);

    // 运行期查询
    size_t hw_line = query_cache_line_size();
    uint32_t p_cores = query_performance_core_count();
    uint64_t mem = query_physical_memory();

    printf("╠──────────────────────────────────────────────────────────╣\n");
    printf("║ 硬件缓存行:   %3zu 字节                                  ║\n", hw_line);
    printf("║ 性能核心数:   %3u 核 (P-Core)                           ║\n", p_cores);
    printf("║ 物理内存:     %3llu GB                                    ║\n",
           mem / (1024ULL * 1024 * 1024));

    // 对齐验证
    bool aligned = validate_cache_line_assumption();
    printf("╠──────────────────────────────────────────────────────────╣\n");
    printf("║ 对齐验证:     %s                                     ║\n",
           aligned ? "通过 ✓" : "不一致 ✗");
    printf("╚══════════════════════════════════════════════════════════╝\n");
}

}  // namespace mslgs
