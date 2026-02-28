/**
 * @file test_alignment.cpp
 * @brief GaussianHotPayload 128-Byte 缓存行对齐全面验证测试
 *
 * 验证项目：
 *   1. 编译期：sizeof == 128, alignof == 128
 *   2. 编译期：所有字段偏移量精确匹配白皮书设计
 *   3. 运行期：aligned_alloc 分配的数组中每个元素地址 mod 128 == 0
 *   4. 运行期：大规模分配（100 万图元）的内存容量与对齐
 *   5. 运行期：Cold Payload 的大小验证
 *   6. 运行期：POD 性质验证（memcpy 安全性）
 *
 * 测试框架：最小化自实现（无外部依赖），返回 0 = 全通过，1 = 有失败
 */

#include "mslgs/types.h"
#include "mslgs/platform.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>

// 极简测试框架
static int g_pass_count = 0;
static int g_fail_count = 0;

#define CHECK(expr, msg) do { \
    if (expr) { \
        g_pass_count++; \
        printf("  [通过] %s\n", msg); \
    } else { \
        g_fail_count++; \
        printf("  [失败] %s  (%s:%d)\n", msg, __FILE__, __LINE__); \
    } \
} while(0)

#define CHECK_EQ(a, b, msg) do { \
    auto _a = (a); auto _b = (b); \
    if (_a == _b) { \
        g_pass_count++; \
        printf("  [通过] %s (值=%zu)\n", msg, (size_t)_a); \
    } else { \
        g_fail_count++; \
        printf("  [失败] %s  (期望=%zu, 实际=%zu, %s:%d)\n", \
               msg, (size_t)_b, (size_t)_a, __FILE__, __LINE__); \
    } \
} while(0)


int main() {
    printf("═══════════════════════════════════════════════════════════\n");
    printf("  MSL-GS 数据结构对齐验证测试 (test_alignment)\n");
    printf("═══════════════════════════════════════════════════════════\n\n");

    // ==== 测试组 1: 编译期大小与对齐 ====
    printf("── 测试组 1: 编译期大小与对齐 ──\n");
    CHECK_EQ(sizeof(mslgs::GaussianHotPayload), (size_t)MSLGS_CACHE_LINE_SIZE,
             "sizeof(HotPayload) == CACHE_LINE_SIZE");
    CHECK_EQ(alignof(mslgs::GaussianHotPayload), (size_t)MSLGS_CACHE_LINE_SIZE,
             "alignof(HotPayload) == CACHE_LINE_SIZE");
    printf("\n");

    // ==== 测试组 2: 字段偏移量 ====
    printf("── 测试组 2: 字段偏移量验证（与 Metal Shader 镜像一致性）──\n");
    CHECK_EQ(offsetof(mslgs::GaussianHotPayload, position),   (size_t)0,  "position   @ 0");
    CHECK_EQ(offsetof(mslgs::GaussianHotPayload, opacity),    (size_t)12, "opacity    @ 12");
    CHECK_EQ(offsetof(mslgs::GaussianHotPayload, cov3d_col1), (size_t)16, "cov3d_col1 @ 16");
    CHECK_EQ(offsetof(mslgs::GaussianHotPayload, cov3d_col2), (size_t)28, "cov3d_col2 @ 28");
    CHECK_EQ(offsetof(mslgs::GaussianHotPayload, base_color), (size_t)40, "base_color @ 40");
    CHECK_EQ(offsetof(mslgs::GaussianHotPayload, conic),      (size_t)52, "conic      @ 52");
    CHECK_EQ(offsetof(mslgs::GaussianHotPayload, mean2d),     (size_t)64, "mean2d     @ 64");
    CHECK_EQ(offsetof(mslgs::GaussianHotPayload, radius),     (size_t)72, "radius     @ 72");
    CHECK_EQ(offsetof(mslgs::GaussianHotPayload, depth),      (size_t)76, "depth      @ 76");
    CHECK_EQ(offsetof(mslgs::GaussianHotPayload, _padding),   (size_t)80, "_padding   @ 80");
    printf("\n");

    // ==== 测试组 3: 小规模对齐验证 ====
    printf("── 测试组 3: 小规模对齐验证 (100 元素) ──\n");
    {
        const size_t N = 100;
        auto* arr = mslgs::allocate_hot_payload(N);
        CHECK(arr != nullptr, "allocate_hot_payload(100) 非空");
        CHECK(mslgs::verify_alignment(arr, N), "100 元素全部 128B 对齐");

        // 验证首尾元素地址
        uintptr_t addr0 = reinterpret_cast<uintptr_t>(&arr[0]);
        uintptr_t addr99 = reinterpret_cast<uintptr_t>(&arr[99]);
        CHECK(addr0 % MSLGS_CACHE_LINE_SIZE == 0, "arr[0] 对齐");
        CHECK(addr99 % MSLGS_CACHE_LINE_SIZE == 0, "arr[99] 对齐");

        // 验证相邻元素间距恰好 128 字节
        CHECK_EQ(addr99 - addr0, (size_t)(99 * 128), "相邻元素步长 = 128B");

        free(arr);
    }
    printf("\n");

    // ==== 测试组 4: 大规模分配 (100 万图元) ====
    printf("── 测试组 4: 大规模分配验证 (1,000,000 图元) ──\n");
    {
        const size_t N = 1000000;
        size_t total_mb = N * sizeof(mslgs::GaussianHotPayload) / (1024 * 1024);
        printf("  分配大小: %zu MB (Hot) + %zu MB (Cold) = %zu MB 总计\n",
               total_mb,
               N * sizeof(mslgs::GaussianColdPayload) / (1024 * 1024),
               total_mb + N * sizeof(mslgs::GaussianColdPayload) / (1024 * 1024));

        auto* hot = mslgs::allocate_hot_payload(N);
        CHECK(hot != nullptr, "分配 100 万 HotPayload 成功");

        if (hot) {
            // 抽样验证（每隔 10 万验证一次，避免耗时过长）
            bool all_aligned = true;
            for (size_t i = 0; i < N; i += 100000) {
                uintptr_t addr = reinterpret_cast<uintptr_t>(&hot[i]);
                if (addr % MSLGS_CACHE_LINE_SIZE != 0) {
                    all_aligned = false;
                    printf("  [失败] hot[%zu] addr=0x%lx mod128=%lu\n",
                           i, addr, addr % MSLGS_CACHE_LINE_SIZE);
                }
            }
            CHECK(all_aligned, "100 万图元抽样对齐验证");
            free(hot);
        }

        auto* cold = mslgs::allocate_cold_payload(N);
        CHECK(cold != nullptr, "分配 100 万 ColdPayload 成功");
        if (cold) free(cold);
    }
    printf("\n");

    // ==== 测试组 5: ColdPayload 验证 ====
    printf("── 测试组 5: ColdPayload 验证 ──\n");
    CHECK_EQ(sizeof(mslgs::GaussianColdPayload), (size_t)180, "sizeof(ColdPayload) == 180");
    printf("\n");

    // ==== 测试组 6: memcpy 安全性（POD 验证）====
    printf("── 测试组 6: memcpy 安全性验证 ──\n");
    {
        auto* a = mslgs::allocate_hot_payload(1);
        auto* b = mslgs::allocate_hot_payload(1);
        CHECK(a && b, "分配两个独立 HotPayload");

        if (a && b) {
            // 填充测试数据
            a->position[0] = 1.5f;
            a->position[1] = 2.5f;
            a->position[2] = 3.5f;
            a->opacity = 0.9f;
            a->base_color[0] = 0.1f;
            a->base_color[1] = 0.2f;
            a->base_color[2] = 0.3f;

            // memcpy 复制
            memcpy(b, a, sizeof(mslgs::GaussianHotPayload));

            // 验证
            CHECK(b->position[0] == 1.5f && b->position[1] == 2.5f && b->position[2] == 3.5f,
                  "memcpy 后 position 一致");
            CHECK(b->opacity == 0.9f, "memcpy 后 opacity 一致");
            CHECK(b->base_color[0] == 0.1f, "memcpy 后 base_color 一致");

            free(a);
            free(b);
        }
    }
    printf("\n");

    // ==== 测试组 7: 硬件缓存行一致性 ====
    printf("── 测试组 7: 编译期/运行期缓存行一致性 ──\n");
    {
        size_t hw_line = mslgs::query_cache_line_size();
        CHECK_EQ(hw_line, (size_t)MSLGS_CACHE_LINE_SIZE, "硬件缓存行 == 编译期常量");
        CHECK(mslgs::validate_cache_line_assumption(), "缓存行假设验证");
    }
    printf("\n");

    // ==== 汇总 ====
    printf("═══════════════════════════════════════════════════════════\n");
    printf("  结果: %d 通过, %d 失败\n", g_pass_count, g_fail_count);
    printf("═══════════════════════════════════════════════════════════\n");

    return (g_fail_count > 0) ? 1 : 0;
}
