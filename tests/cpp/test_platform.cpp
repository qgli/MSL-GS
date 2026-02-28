/**
 * @file test_platform.cpp
 * @brief 平台检测与硬件查询验证测试
 *
 * 验证 platform.h/platform.cpp 的所有公共 API：
 *   - query_cache_line_size()
 *   - query_performance_core_count()
 *   - query_physical_memory()
 *   - validate_cache_line_assumption()
 *   - print_platform_report()
 */

#include "mslgs/platform.h"
#include <cstdio>

static int g_pass = 0, g_fail = 0;

#define CHECK(expr, msg) do { \
    if (expr) { g_pass++; printf("  [通过] %s\n", msg); } \
    else { g_fail++; printf("  [失败] %s\n", msg); } \
} while(0)

int main() {
    printf("═══════════════════════════════════════════════════════════\n");
    printf("  MSL-GS 平台检测验证测试 (test_platform)\n");
    printf("═══════════════════════════════════════════════════════════\n\n");

    // 测试 1: 缓存行查询应返回正值
    printf("── 测试 1: 缓存行查询 ──\n");
    size_t cl = mslgs::query_cache_line_size();
    printf("  查询结果: %zu bytes\n", cl);
    CHECK(cl > 0, "缓存行大小 > 0");
    CHECK(cl == 64 || cl == 128 || cl == 256, "缓存行大小为合理值 (64/128/256)");

    // 测试 2: P-Core 数量
    printf("\n── 测试 2: 性能核心数查询 ──\n");
    uint32_t cores = mslgs::query_performance_core_count();
    printf("  查询结果: %u P-Core(s)\n", cores);
    CHECK(cores > 0, "P-Core 数量 > 0");
    CHECK(cores <= 128, "P-Core 数量合理 (<= 128)");

    // 测试 3: 物理内存
    printf("\n── 测试 3: 物理内存查询 ──\n");
    uint64_t mem = mslgs::query_physical_memory();
    double mem_gb = (double)mem / (1024.0 * 1024.0 * 1024.0);
    printf("  查询结果: %.1f GB\n", mem_gb);
    CHECK(mem > 0, "物理内存 > 0");
    CHECK(mem_gb >= 4.0 && mem_gb <= 1024.0, "物理内存范围合理 (4~1024 GB)");

    // 测试 4: 缓存行一致性验证
    printf("\n── 测试 4: 缓存行一致性验证 ──\n");
    bool consistent = mslgs::validate_cache_line_assumption();
    CHECK(consistent, "编译期/运行期缓存行一致");

    // 测试 5: 平台报告输出
    printf("\n── 测试 5: 完整平台报告 ──\n");
    mslgs::print_platform_report();
    CHECK(true, "print_platform_report() 无崩溃");

    // 汇总
    printf("\n═══════════════════════════════════════════════════════════\n");
    printf("  结果: %d 通过, %d 失败\n", g_pass, g_fail);
    printf("═══════════════════════════════════════════════════════════\n");

    return (g_fail > 0) ? 1 : 0;
}
