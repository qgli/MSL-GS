/**
 * @file test_metal_context.cpp
 * @brief Metal UMA 共享内存桥接测试
 *
 * 验证点:
 *   1. Metal 设备初始化成功
 *   2. 设备名称非空 (Apple M1/M2/M4...)
 *   3. newBufferWithBytesNoCopy 零拷贝绑定 HotPayload
 *   4. 零拷贝验证: Metal buffer contents == 原始指针
 *   5. 数据完整性: 通过 Metal buffer 读回写入的数据
 *   6. 小场景 (非页对齐) 回退到拷贝模式
 *   7. Buffer 释放后句柄为空
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include "mslgs/metal_context.h"
#include "mslgs/types.h"

// ============================================================================
// 测试框架
// ============================================================================

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg, ...) do { \
    if (cond) { \
        printf("  [PASS] " msg "\n", ##__VA_ARGS__); \
        g_pass++; \
    } else { \
        printf("  [FAIL] " msg "\n", ##__VA_ARGS__); \
        g_fail++; \
    } \
} while(0)

#define CHECK_FLOAT(actual, expected, tol, msg, ...) do { \
    float _a = (actual), _e = (expected); \
    if (std::fabs(_a - _e) <= (tol)) { \
        printf("  [PASS] " msg " (%.6f ≈ %.6f)\n", ##__VA_ARGS__, _a, _e); \
        g_pass++; \
    } else { \
        printf("  [FAIL] " msg " (%.6f != %.6f)\n", ##__VA_ARGS__, _a, _e); \
        g_fail++; \
    } \
} while(0)

// ============================================================================
// Test 1: Metal 设备初始化
// ============================================================================

static void test_metal_init() {
    printf("\n--- Test 1: Metal 设备初始化 ---\n");

    mslgs::MetalContextInfo info = mslgs::metal_init();

    CHECK(info.success, "Metal 初始化成功");
    CHECK(!info.device_name.empty(), "设备名称非空: %s", info.device_name.c_str());
    CHECK(info.recommended_working_set_size > 0,
          "推荐工作集: %llu MB",
          (unsigned long long)(info.recommended_working_set_size / (1024*1024)));
    CHECK(info.max_threads_per_threadgroup > 0,
          "最大线程/线程组: %u", info.max_threads_per_threadgroup);
    CHECK(info.page_size > 0, "页大小: %zu bytes", info.page_size);
    CHECK(info.page_size == 16384 || info.page_size == 4096,
          "页大小合理 (16384 或 4096)");

    // 重复初始化应返回缓存结果
    mslgs::MetalContextInfo info2 = mslgs::metal_init();
    CHECK(info2.success, "重复初始化仍成功");
    CHECK(info2.device_name == info.device_name, "设备名一致");

    CHECK(mslgs::metal_is_initialized(), "metal_is_initialized() == true");
    CHECK(mslgs::metal_get_device() != nullptr, "metal_get_device() 非空");
    CHECK(mslgs::metal_get_command_queue() != nullptr, "metal_get_command_queue() 非空");
}

// ============================================================================
// Test 2: 大场景零拷贝绑定 (页对齐路径)
// ============================================================================

static void test_zero_copy_large() {
    printf("\n--- Test 2: 大场景零拷贝绑定 ---\n");

    mslgs::MetalContextInfo info = mslgs::metal_init();
    size_t page_sz = info.page_size;

    // 确保 N * 128 >= page_size 且是页对齐的
    // page_size = 16384, 16384 / 128 = 128 个高斯
    size_t N = (page_sz / sizeof(mslgs::GaussianHotPayload));
    // 保证是页大小的整数倍
    size_t total_bytes = N * sizeof(mslgs::GaussianHotPayload);
    CHECK(total_bytes == page_sz, "总字节数 == 页大小 (%zu == %zu)", total_bytes, page_sz);

    // 分配页对齐内存
    mslgs::GaussianHotPayload* hot = static_cast<mslgs::GaussianHotPayload*>(
        aligned_alloc(page_sz, total_bytes)
    );
    CHECK(hot != nullptr, "页对齐分配成功");
    memset(hot, 0, total_bytes);

    // 写入测试数据
    for (size_t i = 0; i < N; ++i) {
        hot[i].position[0] = (float)i;
        hot[i].position[1] = (float)i * 2.0f;
        hot[i].position[2] = (float)i * 3.0f;
        hot[i].opacity = 0.5f + (float)i / (float)N * 0.1f;
    }

    // 绑定为 Metal Buffer
    mslgs::MetalBuffer buf = {};
    int rc = mslgs::metal_bind_hot_payload(hot, N, buf);
    CHECK(rc == 0, "metal_bind_hot_payload 返回 0");
    CHECK(buf.handle != nullptr, "Buffer handle 非空");
    CHECK(buf.length == total_bytes, "Buffer length == %zu", total_bytes);

    // 零拷贝验证: contents 应等于原始指针
    if (buf.is_no_copy) {
        CHECK(buf.contents == (void*)hot, "零拷贝: contents == 原始指针 (%p == %p)",
              buf.contents, (void*)hot);
        printf("  [INFO] 零拷贝路径 (newBufferWithBytesNoCopy) 成功!\n");
    } else {
        printf("  [INFO] 回退到拷贝模式 (newBufferWithBytes)\n");
        // 拷贝模式下也验证数据已复制
        CHECK(buf.contents != nullptr, "拷贝模式: contents 非空");
    }

    // 数据完整性验证: 通过 Metal buffer 读回
    auto* read_back = static_cast<mslgs::GaussianHotPayload*>(buf.contents);
    bool data_ok = true;
    for (size_t i = 0; i < N; ++i) {
        if (read_back[i].position[0] != (float)i ||
            read_back[i].position[1] != (float)i * 2.0f ||
            read_back[i].position[2] != (float)i * 3.0f) {
            data_ok = false;
            printf("  [FAIL] 数据不一致 @ index %zu\n", i);
            g_fail++;
            break;
        }
    }
    if (data_ok) {
        CHECK(true, "数据完整性验证通过 (%zu 个高斯)", N);
    }

    // 释放
    mslgs::metal_release_buffer(buf);
    CHECK(buf.handle == nullptr, "释放后 handle == nullptr");
    CHECK(buf.contents == nullptr, "释放后 contents == nullptr");

    free(hot);
}

// ============================================================================
// Test 3: 小场景回退路径
// ============================================================================

static void test_fallback_small() {
    printf("\n--- Test 3: 小场景回退路径 ---\n");

    // 5 个高斯 = 640 bytes, 远小于页大小
    size_t N = 5;
    mslgs::GaussianHotPayload* hot = mslgs::allocate_hot_payload(N);
    CHECK(hot != nullptr, "分配成功");

    hot[0].position[0] = 42.0f;
    hot[0].opacity = 0.9f;

    mslgs::MetalBuffer buf = {};
    int rc = mslgs::metal_bind_hot_payload(hot, N, buf);
    CHECK(rc == 0, "绑定成功");
    CHECK(buf.handle != nullptr, "Buffer handle 非空");

    // 小场景大概率走拷贝路径（640 bytes 不是页对齐的）
    printf("  [INFO] 模式: %s\n", buf.is_no_copy ? "零拷贝" : "拷贝");

    // 验证数据
    auto* rb = static_cast<mslgs::GaussianHotPayload*>(buf.contents);
    CHECK_FLOAT(rb[0].position[0], 42.0f, 1e-6f, "回读 position[0]");
    CHECK_FLOAT(rb[0].opacity, 0.9f, 1e-6f, "回读 opacity");

    mslgs::metal_release_buffer(buf);
    free(hot);
}

// ============================================================================
// Test 4: 空/无效输入
// ============================================================================

static void test_error_handling() {
    printf("\n--- Test 4: 错误处理 ---\n");

    mslgs::MetalBuffer buf = {};

    int rc1 = mslgs::metal_bind_hot_payload(nullptr, 100, buf);
    CHECK(rc1 < 0, "nullptr payload → 错误 (%d)", rc1);

    mslgs::GaussianHotPayload dummy;
    int rc2 = mslgs::metal_bind_hot_payload(&dummy, 0, buf);
    CHECK(rc2 < 0, "count=0 → 错误 (%d)", rc2);

    // create_buffer
    mslgs::MetalBuffer buf2 = {};
    int rc3 = mslgs::metal_create_buffer(4096, buf2);
    CHECK(rc3 == 0, "metal_create_buffer(4096) 成功");
    CHECK(buf2.handle != nullptr, "通用 buffer handle 非空");
    CHECK(buf2.length == 4096, "通用 buffer length == 4096");
    mslgs::metal_release_buffer(buf2);
}

// ============================================================================
// Test 5: 真实场景级别测试 (100,000 高斯)
// ============================================================================

static void test_large_scene_binding() {
    printf("\n--- Test 5: 100K 高斯绑定测试 ---\n");

    size_t N = 100000;
    mslgs::GaussianHotPayload* hot = mslgs::allocate_hot_payload(N);
    CHECK(hot != nullptr, "分配 100K 高斯 Hot 内存");

    size_t total_bytes = N * sizeof(mslgs::GaussianHotPayload);
    printf("  内存: %.1f MB\n", total_bytes / (1024.0 * 1024.0));

    // 写入测试模式
    for (size_t i = 0; i < N; ++i) {
        hot[i].position[0] = (float)(i % 1000);
        hot[i].opacity = 0.5f;
    }

    mslgs::MetalBuffer buf = {};
    int rc = mslgs::metal_bind_hot_payload(hot, N, buf);
    CHECK(rc == 0, "100K 绑定成功");
    printf("  [INFO] 模式: %s\n", buf.is_no_copy ? "零拷贝" : "拷贝");

    // 抽样验证
    auto* rb = static_cast<mslgs::GaussianHotPayload*>(buf.contents);
    CHECK_FLOAT(rb[0].position[0], 0.0f, 1e-6f, "rb[0].position[0]");
    CHECK_FLOAT(rb[999].position[0], 999.0f, 1e-6f, "rb[999].position[0]");
    CHECK_FLOAT(rb[99999].position[0], 999.0f, 1e-6f, "rb[99999].position[0]");
    CHECK_FLOAT(rb[50000].opacity, 0.5f, 1e-6f, "rb[50000].opacity");

    mslgs::metal_release_buffer(buf);
    free(hot);
}

// ============================================================================
// Main
// ============================================================================

int main() {
    printf("===================================================================\n");
    printf("  MSL-GS Metal UMA 共享内存桥接测试\n");
    printf("===================================================================\n");

    mslgs::metal_print_info();

    test_metal_init();
    test_zero_copy_large();
    test_fallback_small();
    test_error_handling();
    test_large_scene_binding();

    printf("\n===================================================================\n");
    printf("  结果: %d/%d 通过\n", g_pass, g_pass + g_fail);
    printf("===================================================================\n");

    return g_fail > 0 ? 1 : 0;
}
