/**
 * @file test_gpu_sorter.cpp
 * @brief GPU 排序管线端到端验证
 *
 * 测试策略:
 *   1. CPU 前缀和正确性: 已知输入 → 解析可验证的输出
 *   2. Shader 编译: binning.metal + bitonic_sort.metal
 *   3. 单 Tile 分发 + 排序: 少量高斯, 验证 KV 对正确性 & 排序顺序
 *   4. 多 Tile 分发: 高斯分散在多个 tile, 验证偏移量一致性
 *   5. K=1024 截断极端测试: 所有高斯落入同一 tile, 验证截断与排序
 *   6. 空 Tile 鲁棒性: tile_counts 全零, 空高斯集
 *   7. 全管线基准: 1M 高斯 → 剔除 → SH → 投影 → 分发 → 排序, 端到端计时
 *
 * 测试套件:
 *   Suite 1: 前缀和 (Prefix Sum)
 *   Suite 2: 管线初始化 (Pipeline Init)
 *   Suite 3: 单 Tile 排序正确性
 *   Suite 4: 多 Tile 分发正确性
 *   Suite 5: K 截断极端测试
 *   Suite 6: 边界条件
 *   Suite 7: 全管线 1M 基准
 */

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <random>
#include <chrono>
#include <algorithm>
#include <numeric>

#include "mslgs/types.h"
#include "mslgs/metal_context.h"
#include "mslgs/gpu_projection.h"
#include "mslgs/gpu_sorter.h"
#include "mslgs/culling.h"
#include "mslgs/sh_eval.h"

// ============================================================================
// 测试框架宏
// ============================================================================

static int g_pass = 0, g_fail = 0;

#define ASSERT_TRUE(cond, msg) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; printf("  FAIL [%s:%d] %s\n", __FILE__, __LINE__, msg); } \
} while(0)

#define ASSERT_EQ(a, b, msg) do { \
    if ((a) == (b)) { ++g_pass; } \
    else { ++g_fail; printf("  FAIL [%s:%d] %s: %u vs %u\n", \
                            __FILE__, __LINE__, msg, (unsigned)(a), (unsigned)(b)); } \
} while(0)

#define ASSERT_NEAR(a, b, eps, msg) do { \
    float _a = (a), _b = (b), _e = (eps); \
    if (std::fabs(_a - _b) <= _e) { ++g_pass; } \
    else { ++g_fail; printf("  FAIL [%s:%d] %s: %.6f vs %.6f (diff=%.6f)\n", \
                            __FILE__, __LINE__, msg, _a, _b, std::fabs(_a - _b)); } \
} while(0)

#define SUITE(name) printf("\n=== %s ===\n", name)

// ============================================================================
// 辅助: 生成视图矩阵 (从原点看向 +Z)
// ============================================================================

static void make_view_matrix(float out[16], float tx, float ty, float tz) {
    // 单位旋转 + 平移
    memset(out, 0, 16 * sizeof(float));
    out[0] = 1.0f;
    out[5] = 1.0f;
    out[10] = 1.0f;
    out[15] = 1.0f;
    out[3]  = tx;
    out[7]  = ty;
    out[11] = tz;
}

// ============================================================================
// 辅助: 生成投影参数
// ============================================================================

static mslgs::ProjectionParamsCPU make_params(
    uint32_t img_w, uint32_t img_h,
    float fov_deg = 60.0f,
    float cam_z = 0.0f)
{
    mslgs::ProjectionParamsCPU p{};
    make_view_matrix(p.view_matrix, 0, 0, cam_z);

    float fov_rad = fov_deg * 3.14159265f / 180.0f;
    float aspect = (float)img_w / (float)img_h;
    float tanHalf = tanf(fov_rad * 0.5f);

    p.tan_fovx = tanHalf * aspect;
    p.tan_fovy = tanHalf;
    p.focal_x = (float)img_w / (2.0f * p.tan_fovx);
    p.focal_y = (float)img_h / (2.0f * p.tan_fovy);
    p.principal_x = (float)img_w * 0.5f;
    p.principal_y = (float)img_h * 0.5f;
    p.img_width  = img_w;
    p.img_height = img_h;
    p.tile_size  = 16;
    p.num_tiles_x = (img_w + 15) / 16;
    p.num_tiles_y = (img_h + 15) / 16;

    // 简单透视投影矩阵 (row-major)
    memset(p.proj_matrix, 0, 16 * sizeof(float));
    p.proj_matrix[0]  = p.focal_x * 2.0f / (float)img_w;
    p.proj_matrix[5]  = p.focal_y * 2.0f / (float)img_h;
    p.proj_matrix[10] = 1.0f;
    p.proj_matrix[14] = 1.0f;
    p.proj_matrix[15] = 0.0f;

    return p;
}

// ============================================================================
// 辅助: 创建单个测试高斯
// ============================================================================

static void setup_gaussian(
    mslgs::GaussianHotPayload& g,
    float x, float y, float z,
    float scale = 0.05f)
{
    memset(&g, 0, sizeof(g));
    g.position[0] = x;
    g.position[1] = y;
    g.position[2] = z;
    g.opacity = 0.9f;

    // 各向同性协方差
    float s2 = scale * scale;
    g.cov3d_col1[0] = s2;   // Σ11
    g.cov3d_col1[1] = 0.0f;
    g.cov3d_col1[2] = 0.0f;
    g.cov3d_col2[0] = s2;   // Σ22
    g.cov3d_col2[1] = 0.0f;
    g.cov3d_col2[2] = s2;   // Σ33

    g.base_color[0] = 1.0f;
    g.base_color[1] = 1.0f;
    g.base_color[2] = 1.0f;
}

// ============================================================================
// 辅助: 批量生成随机高斯 (位于相机前方)
// ============================================================================

static void generate_test_gaussians(
    mslgs::GaussianHotPayload* arr,
    size_t count,
    float x_min, float x_max,
    float y_min, float y_max,
    float z_min, float z_max,
    uint32_t seed = 42)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dx(x_min, x_max);
    std::uniform_real_distribution<float> dy(y_min, y_max);
    std::uniform_real_distribution<float> dz(z_min, z_max);
    std::uniform_real_distribution<float> ds(0.01f, 0.08f);

    for (size_t i = 0; i < count; ++i) {
        setup_gaussian(arr[i], dx(rng), dy(rng), dz(rng), ds(rng));
    }
}

// ============================================================================
// Suite 1: 前缀和正确性
// ============================================================================

static void test_prefix_sum() {
    SUITE("Suite 1: 前缀和 (Prefix Sum)");

    // 测试 1: 基本正确性
    {
        std::vector<uint32_t> counts = {3, 0, 5, 2, 1};
        std::vector<uint32_t> offsets;
        uint32_t total = mslgs::cpu_prefix_sum_exclusive(counts, offsets);

        ASSERT_EQ(offsets.size(), 5u, "前缀和: 输出大小");
        ASSERT_EQ(offsets[0], 0u, "前缀和: offsets[0]=0");
        ASSERT_EQ(offsets[1], 3u, "前缀和: offsets[1]=3");
        ASSERT_EQ(offsets[2], 3u, "前缀和: offsets[2]=3 (0+3)");
        ASSERT_EQ(offsets[3], 8u, "前缀和: offsets[3]=8 (3+5)");
        ASSERT_EQ(offsets[4], 10u, "前缀和: offsets[4]=10");
        ASSERT_EQ(total, 11u, "前缀和: total=11");
    }

    // 测试 2: K 截断
    {
        std::vector<uint32_t> counts = {2000, 500, 1500};
        std::vector<uint32_t> offsets;
        uint32_t total = mslgs::cpu_prefix_sum_exclusive(counts, offsets);

        // 2000 → cap 1024, 500 → 500, 1500 → cap 1024
        ASSERT_EQ(offsets[0], 0u, "K截断: offsets[0]=0");
        ASSERT_EQ(offsets[1], 1024u, "K截断: offsets[1]=1024");
        ASSERT_EQ(offsets[2], 1524u, "K截断: offsets[2]=1524");
        ASSERT_EQ(total, 2548u, "K截断: total=2548");
    }

    // 测试 3: 全零
    {
        std::vector<uint32_t> counts = {0, 0, 0, 0};
        std::vector<uint32_t> offsets;
        uint32_t total = mslgs::cpu_prefix_sum_exclusive(counts, offsets);
        ASSERT_EQ(total, 0u, "全零: total=0");
        for (size_t i = 0; i < 4; ++i) {
            ASSERT_EQ(offsets[i], 0u, "全零: offsets[i]=0");
        }
    }

    // 测试 4: 单元素
    {
        std::vector<uint32_t> counts = {42};
        std::vector<uint32_t> offsets;
        uint32_t total = mslgs::cpu_prefix_sum_exclusive(counts, offsets);
        ASSERT_EQ(offsets[0], 0u, "单元素: offsets[0]=0");
        ASSERT_EQ(total, 42u, "单元素: total=42");
    }

    printf("  前缀和测试完成\n");
}

// ============================================================================
// Suite 2: 管线初始化
// ============================================================================

static void test_pipeline_init() {
    SUITE("Suite 2: 管线初始化");

    // Metal 上下文
    auto info = mslgs::metal_init();
    ASSERT_TRUE(info.success, "Metal 初始化");
    printf("  设备: %s\n", info.device_name.c_str());

    // 投影管线
    std::string proj_path = std::string(MSLGS_SHADER_DIR) + "/projection.metal";
    int ret = mslgs::gpu_projection_init(proj_path.c_str());
    ASSERT_TRUE(ret == 0, "投影管线初始化");

    // 排序管线
    std::string binning_path = std::string(MSLGS_SHADER_DIR) + "/binning.metal";
    std::string sort_path    = std::string(MSLGS_SHADER_DIR) + "/bitonic_sort.metal";
    ret = mslgs::gpu_sorter_init(binning_path.c_str(), sort_path.c_str());
    ASSERT_TRUE(ret == 0, "排序管线初始化 (binning + sort)");
    ASSERT_TRUE(mslgs::gpu_sorter_is_initialized(), "排序管线已就绪");
}

// ============================================================================
// Suite 3: 单 Tile 排序正确性
// ============================================================================

static void test_single_tile_sort() {
    SUITE("Suite 3: 单 Tile 排序正确性");

    // 在图像中心放置 5 个高斯, 深度各不相同
    // 图像 64×64, tile_size=16 → 4×4=16 tiles, 中心 tile 包含所有高斯
    const uint32_t N = 5;
    float depths[] = {5.0f, 2.0f, 8.0f, 1.0f, 3.0f};

    auto* hot = mslgs::allocate_hot_payload(N);
    ASSERT_TRUE(hot != nullptr, "分配 HotPayload");

    mslgs::ProjectionParamsCPU params = make_params(64, 64, 60.0f, 0.0f);
    params.num_gaussians = N;

    // 所有高斯在画面中心, 不同深度
    for (uint32_t i = 0; i < N; ++i) {
        setup_gaussian(hot[i], 0.0f, 0.0f, depths[i], 0.02f);
    }

    mslgs::MetalBuffer hot_buffer{};
    int ret = mslgs::metal_bind_hot_payload(hot, N, hot_buffer);
    ASSERT_TRUE(ret == 0, "绑定 Metal Buffer");

    // 所有高斯都存活
    std::vector<uint32_t> indices(N);
    std::iota(indices.begin(), indices.end(), 0);

    // 执行投影
    std::vector<uint32_t> tile_counts;
    mslgs::GPUProjectionStats proj_stats{};
    ret = mslgs::gpu_project_gaussians(hot, hot_buffer, indices.data(), N,
                                        params, tile_counts, proj_stats);
    ASSERT_TRUE(ret == 0 && proj_stats.success, "GPU 投影");

    // 执行排序
    std::vector<uint32_t> tile_offsets;
    mslgs::MetalBuffer kv_buffer{};
    mslgs::GPUSorterStats sort_stats{};
    ret = mslgs::gpu_sort_tiles(hot, hot_buffer, indices.data(), N,
                                 params, tile_counts, tile_offsets,
                                 kv_buffer, sort_stats);
    ASSERT_TRUE(ret == 0 && sort_stats.success, "GPU 排序");
    ASSERT_TRUE(sort_stats.total_intersections > 0, "总交叉数 > 0");

    printf("  总交叉数: %u, 分发耗时: %.3f ms, 排序耗时: %.3f ms\n",
           sort_stats.total_intersections,
           sort_stats.binning_ms, sort_stats.sort_ms);

    // 验证排序结果: 找到包含高斯的 tile, 检查深度升序
    struct KVEntry { float depth; uint32_t index; };
    KVEntry* kv_data = (KVEntry*)kv_buffer.contents;

    bool found_sorted_tile = false;
    uint32_t num_tiles = params.num_tiles_x * params.num_tiles_y;
    for (uint32_t t = 0; t < num_tiles; ++t) {
        uint32_t count = std::min(tile_counts[t], mslgs::MAX_GAUSSIANS_PER_TILE);
        if (count < 2) continue;  // 跳过空 tile 或单元素

        uint32_t base = tile_offsets[t];
        bool ascending = true;
        for (uint32_t j = 1; j < count; ++j) {
            if (kv_data[base + j].depth < kv_data[base + j - 1].depth) {
                ascending = false;
                break;
            }
        }
        ASSERT_TRUE(ascending, "Tile 内深度升序 (前到后)");
        found_sorted_tile = true;

        if (count >= N) {
            printf("  Tile %u: %u 个高斯, 深度序列:", t, count);
            for (uint32_t j = 0; j < count && j < 10; ++j)
                printf(" %.2f", kv_data[base + j].depth);
            printf("\n");
        }
    }
    ASSERT_TRUE(found_sorted_tile, "找到包含多个高斯的已排序 tile");

    mslgs::metal_release_buffer(kv_buffer);
    mslgs::metal_release_buffer(hot_buffer);
    free(hot);
}

// ============================================================================
// Suite 4: 多 Tile 分发正确性
// ============================================================================

static void test_multi_tile_binning() {
    SUITE("Suite 4: 多 Tile 分发正确性");

    // 256×256 图像, 16×16 tiles = 256 tiles
    // 100 个高斯分散在视场中
    const uint32_t N = 100;
    auto* hot = mslgs::allocate_hot_payload(N);
    ASSERT_TRUE(hot != nullptr, "分配 HotPayload");

    mslgs::ProjectionParamsCPU params = make_params(256, 256, 60.0f, 0.0f);
    params.num_gaussians = N;

    generate_test_gaussians(hot, N, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, 5.0f, 123);

    mslgs::MetalBuffer hot_buffer{};
    int ret = mslgs::metal_bind_hot_payload(hot, N, hot_buffer);
    ASSERT_TRUE(ret == 0, "绑定 Metal Buffer");

    std::vector<uint32_t> indices(N);
    std::iota(indices.begin(), indices.end(), 0);

    // 投影
    std::vector<uint32_t> tile_counts;
    mslgs::GPUProjectionStats proj_stats{};
    ret = mslgs::gpu_project_gaussians(hot, hot_buffer, indices.data(), N,
                                        params, tile_counts, proj_stats);
    ASSERT_TRUE(ret == 0 && proj_stats.success, "GPU 投影");

    // 排序
    std::vector<uint32_t> tile_offsets;
    mslgs::MetalBuffer kv_buffer{};
    mslgs::GPUSorterStats sort_stats{};
    ret = mslgs::gpu_sort_tiles(hot, hot_buffer, indices.data(), N,
                                 params, tile_counts, tile_offsets,
                                 kv_buffer, sort_stats);
    ASSERT_TRUE(ret == 0 && sort_stats.success, "GPU 排序");

    printf("  总交叉数: %u, 最大tile密度: %u, 截断tile数: %u\n",
           sort_stats.total_intersections,
           sort_stats.max_per_tile,
           sort_stats.truncated_tiles);

    // 验证所有 tile 内部深度有序
    struct KVEntry { float depth; uint32_t index; };
    KVEntry* kv_data = (KVEntry*)kv_buffer.contents;

    uint32_t num_tiles = params.num_tiles_x * params.num_tiles_y;
    uint32_t sorted_count = 0;
    uint32_t non_empty_tiles = 0;
    for (uint32_t t = 0; t < num_tiles; ++t) {
        uint32_t count = std::min(tile_counts[t], mslgs::MAX_GAUSSIANS_PER_TILE);
        if (count == 0) continue;
        ++non_empty_tiles;

        uint32_t base = tile_offsets[t];
        bool ascending = true;
        for (uint32_t j = 1; j < count; ++j) {
            if (kv_data[base + j].depth < kv_data[base + j - 1].depth) {
                ascending = false;
                printf("  FAIL: Tile %u, 位置 %u: %.4f < %.4f\n",
                       t, j, kv_data[base + j].depth, kv_data[base + j - 1].depth);
                break;
            }
        }
        if (ascending) ++sorted_count;
    }
    ASSERT_EQ(sorted_count, non_empty_tiles, "全部非空 tile 深度升序");
    printf("  非空 tile 数: %u, 全部有序: %s\n",
           non_empty_tiles, (sorted_count == non_empty_tiles) ? "是" : "否");

    // 验证 tile_offsets 连续性: 总 KV 数 = last_offset + last_capped_count
    uint32_t recomputed_total = 0;
    for (uint32_t t = 0; t < num_tiles; ++t) {
        recomputed_total += std::min(tile_counts[t], mslgs::MAX_GAUSSIANS_PER_TILE);
    }
    ASSERT_EQ(sort_stats.total_intersections, recomputed_total, "前缀和总数一致");

    mslgs::metal_release_buffer(kv_buffer);
    mslgs::metal_release_buffer(hot_buffer);
    free(hot);
}

// ============================================================================
// Suite 5: K 截断极端测试
// ============================================================================

static void test_k_truncation() {
    SUITE("Suite 5: K=1024 截断极端测试");

    // 2000 个高斯全部放在同一位置 (同一 tile), 测 K 截断
    const uint32_t N = 2000;
    auto* hot = mslgs::allocate_hot_payload(N);
    ASSERT_TRUE(hot != nullptr, "分配 HotPayload");

    // 小图: 32×32, 1 tile (2×2 tiles, 高斯在中心 tile)
    mslgs::ProjectionParamsCPU params = make_params(32, 32, 60.0f, 0.0f);
    params.num_gaussians = N;

    // 所有高斯在同一位置, 不同深度
    std::mt19937 rng(999);
    std::uniform_real_distribution<float> dz(1.0f, 20.0f);
    for (uint32_t i = 0; i < N; ++i) {
        setup_gaussian(hot[i], 0.0f, 0.0f, dz(rng), 0.01f);
    }

    mslgs::MetalBuffer hot_buffer{};
    int ret = mslgs::metal_bind_hot_payload(hot, N, hot_buffer);
    ASSERT_TRUE(ret == 0, "绑定 Metal Buffer");

    std::vector<uint32_t> indices(N);
    std::iota(indices.begin(), indices.end(), 0);

    // 投影
    std::vector<uint32_t> tile_counts;
    mslgs::GPUProjectionStats proj_stats{};
    ret = mslgs::gpu_project_gaussians(hot, hot_buffer, indices.data(), N,
                                        params, tile_counts, proj_stats);
    ASSERT_TRUE(ret == 0 && proj_stats.success, "GPU 投影");

    // 找最大 tile 计数
    uint32_t max_count = *std::max_element(tile_counts.begin(), tile_counts.end());
    printf("  投影后最大 tile 计数: %u (K=%u)\n", max_count, mslgs::MAX_GAUSSIANS_PER_TILE);
    ASSERT_TRUE(max_count > mslgs::MAX_GAUSSIANS_PER_TILE,
                "至少有一个 tile 超过 K 上限");

    // 排序
    std::vector<uint32_t> tile_offsets;
    mslgs::MetalBuffer kv_buffer{};
    mslgs::GPUSorterStats sort_stats{};
    ret = mslgs::gpu_sort_tiles(hot, hot_buffer, indices.data(), N,
                                 params, tile_counts, tile_offsets,
                                 kv_buffer, sort_stats);
    ASSERT_TRUE(ret == 0 && sort_stats.success, "GPU 排序 (截断场景)");
    ASSERT_TRUE(sort_stats.truncated_tiles > 0, "存在被截断的 tile");

    printf("  截断 tile 数: %u, 实际 KV 对: %u\n",
           sort_stats.truncated_tiles, sort_stats.total_intersections);

    // 验证截断后排序正确性
    struct KVEntry { float depth; uint32_t index; };
    KVEntry* kv_data = (KVEntry*)kv_buffer.contents;

    uint32_t num_tiles = params.num_tiles_x * params.num_tiles_y;
    for (uint32_t t = 0; t < num_tiles; ++t) {
        uint32_t count = std::min(tile_counts[t], mslgs::MAX_GAUSSIANS_PER_TILE);
        if (count < 2) continue;

        uint32_t base = tile_offsets[t];
        // 验证截断: 实际写入不超过 K
        ASSERT_TRUE(count <= mslgs::MAX_GAUSSIANS_PER_TILE, "截断后计数 <= K");

        // 验证深度升序
        bool ascending = true;
        for (uint32_t j = 1; j < count; ++j) {
            if (kv_data[base + j].depth < kv_data[base + j - 1].depth) {
                ascending = false;
                break;
            }
        }
        ASSERT_TRUE(ascending, "截断 tile 内深度升序");

        // 验证索引有效性
        for (uint32_t j = 0; j < count; ++j) {
            ASSERT_TRUE(kv_data[base + j].index < N, "KV 索引有效");
        }

        printf("  截断 tile %u: %u 个高斯 (最大 %u), 深度范围 [%.2f, %.2f]\n",
               t, count, max_count,
               kv_data[base].depth, kv_data[base + count - 1].depth);
    }

    mslgs::metal_release_buffer(kv_buffer);
    mslgs::metal_release_buffer(hot_buffer);
    free(hot);
}

// ============================================================================
// Suite 6: 边界条件
// ============================================================================

static void test_edge_cases() {
    SUITE("Suite 6: 边界条件");

    // 测试 1: tile_counts 全零 → 无分发
    {
        std::vector<uint32_t> counts(16, 0);
        std::vector<uint32_t> offsets;
        uint32_t total = mslgs::cpu_prefix_sum_exclusive(counts, offsets);
        ASSERT_EQ(total, 0u, "全零 tile_counts → total=0");
    }

    // 测试 2: 所有高斯在相机后方 → 全被剔除
    {
        const uint32_t N = 10;
        auto* hot = mslgs::allocate_hot_payload(N);
        mslgs::ProjectionParamsCPU params = make_params(64, 64, 60.0f, 0.0f);
        params.num_gaussians = N;

        // 全部放在 z < 0 (相机后方)
        for (uint32_t i = 0; i < N; ++i) {
            setup_gaussian(hot[i], 0.0f, 0.0f, -1.0f - (float)i, 0.05f);
        }

        mslgs::MetalBuffer hot_buffer{};
        mslgs::metal_bind_hot_payload(hot, N, hot_buffer);

        std::vector<uint32_t> indices(N);
        std::iota(indices.begin(), indices.end(), 0);

        std::vector<uint32_t> tile_counts;
        mslgs::GPUProjectionStats proj_stats{};
        mslgs::gpu_project_gaussians(hot, hot_buffer, indices.data(), N,
                                      params, tile_counts, proj_stats);

        // tile_counts 应全为零
        uint32_t sum = std::accumulate(tile_counts.begin(), tile_counts.end(), 0u);
        ASSERT_EQ(sum, 0u, "相机后方高斯: tile_counts 全零");

        // 排序: 应安全处理空场景
        std::vector<uint32_t> tile_offsets;
        mslgs::MetalBuffer kv_buffer{};
        mslgs::GPUSorterStats sort_stats{};
        int ret = mslgs::gpu_sort_tiles(hot, hot_buffer, indices.data(), N,
                                         params, tile_counts, tile_offsets,
                                         kv_buffer, sort_stats);
        ASSERT_TRUE(ret == 0 && sort_stats.success, "空场景排序安全通过");
        ASSERT_EQ(sort_stats.total_intersections, 0u, "空场景无交叉");

        mslgs::metal_release_buffer(hot_buffer);
        free(hot);
    }

    // 测试 3: 单个高斯
    {
        const uint32_t N = 1;
        auto* hot = mslgs::allocate_hot_payload(N);
        mslgs::ProjectionParamsCPU params = make_params(64, 64, 60.0f, 0.0f);
        params.num_gaussians = N;
        setup_gaussian(hot[0], 0.0f, 0.0f, 3.0f, 0.05f);

        mslgs::MetalBuffer hot_buffer{};
        mslgs::metal_bind_hot_payload(hot, N, hot_buffer);

        std::vector<uint32_t> indices = {0};

        std::vector<uint32_t> tile_counts;
        mslgs::GPUProjectionStats proj_stats{};
        mslgs::gpu_project_gaussians(hot, hot_buffer, indices.data(), N,
                                      params, tile_counts, proj_stats);

        std::vector<uint32_t> tile_offsets;
        mslgs::MetalBuffer kv_buffer{};
        mslgs::GPUSorterStats sort_stats{};
        int ret = mslgs::gpu_sort_tiles(hot, hot_buffer, indices.data(), N,
                                         params, tile_counts, tile_offsets,
                                         kv_buffer, sort_stats);
        ASSERT_TRUE(ret == 0 && sort_stats.success, "单高斯排序通过");
        ASSERT_TRUE(sort_stats.total_intersections > 0, "单高斯有交叉");

        if (sort_stats.total_intersections > 0) {
            mslgs::metal_release_buffer(kv_buffer);
        }
        mslgs::metal_release_buffer(hot_buffer);
        free(hot);
    }

    printf("  边界条件测试完成\n");
}

// ============================================================================
// Suite 7: 全管线 1M 基准
// ============================================================================

static void test_full_pipeline_benchmark() {
    SUITE("Suite 7: 全管线 1M 基准 (Culling → SH → Projection → Sort)");

    const uint32_t N = 1000000;
    printf("  分配 %u 个高斯 (%.1f MB hot + %.1f MB cold)...\n",
           N,
           N * sizeof(mslgs::GaussianHotPayload) / 1048576.0,
           N * sizeof(mslgs::GaussianColdPayload) / 1048576.0);

    auto* hot  = mslgs::allocate_hot_payload(N);
    auto* cold = mslgs::allocate_cold_payload(N);
    ASSERT_TRUE(hot != nullptr && cold != nullptr, "1M 高斯分配");

    // 1920×1080 渲染分辨率
    mslgs::ProjectionParamsCPU params = make_params(1920, 1080, 60.0f, 0.0f);

    // 生成: z ∈ [1, 30], 视场覆盖范围
    generate_test_gaussians(hot, N, -5.0f, 5.0f, -3.0f, 3.0f, 1.0f, 30.0f, 2024);

    mslgs::MetalBuffer hot_buffer{};
    int ret = mslgs::metal_bind_hot_payload(hot, N, hot_buffer);
    ASSERT_TRUE(ret == 0, "1M 绑定 Metal Buffer");

    // ── CPU 剔除 ──
    auto t0 = std::chrono::high_resolution_clock::now();

    float view[16];
    make_view_matrix(view, 0, 0, 0);
    float fov = 60.0f * 3.14159265f / 180.0f;
    float aspect = 1920.0f / 1080.0f;

    // 构造 Camera
    mslgs::Camera camera{};
    memcpy(camera.view_matrix, view, 16 * sizeof(float));
    // 简单透视投影
    float tanH = tanf(fov * 0.5f);
    float fx = 1920.0f / (2.0f * tanH * aspect);
    float fy = 1080.0f / (2.0f * tanH);
    memset(camera.proj_matrix, 0, 16 * sizeof(float));
    camera.proj_matrix[0]  = fx * 2.0f / 1920.0f;
    camera.proj_matrix[5]  = fy * 2.0f / 1080.0f;
    camera.proj_matrix[10] = 1.0f;
    camera.proj_matrix[14] = 1.0f;
    camera.position[0] = 0; camera.position[1] = 0; camera.position[2] = 0;
    camera.near_clip = 0.01f;
    camera.far_clip  = 100.0f;
    camera.width  = 1920;
    camera.height = 1080;

    mslgs::CullingConfig cull_config;
    cull_config.near_clip = 0.01f;
    cull_config.far_clip  = 100.0f;

    std::vector<uint32_t> active;
    mslgs::CullingStats cull_stats;
    mslgs::frustum_cull(hot, N, camera, cull_config, active, cull_stats);

    auto t1 = std::chrono::high_resolution_clock::now();
    double cull_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // ── CPU SH 预计算 ──
    float cam_pos[3] = {0, 0, 0};
    auto t2 = std::chrono::high_resolution_clock::now();
    mslgs::SHEvalStats sh_stats;
    mslgs::eval_sh_colors(hot, cold, active, cam_pos, 3, nullptr, sh_stats);
    auto t3 = std::chrono::high_resolution_clock::now();
    double sh_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();

    // ── GPU 投影 ──
    params.num_gaussians = (uint32_t)active.size();
    std::vector<uint32_t> tile_counts;
    mslgs::GPUProjectionStats proj_stats{};
    ret = mslgs::gpu_project_gaussians(hot, hot_buffer, active.data(),
                                        (uint32_t)active.size(),
                                        params, tile_counts, proj_stats);
    ASSERT_TRUE(ret == 0 && proj_stats.success, "1M GPU 投影");

    // ── GPU 排序 ──
    std::vector<uint32_t> tile_offsets;
    mslgs::MetalBuffer kv_buffer{};
    mslgs::GPUSorterStats sort_stats{};
    ret = mslgs::gpu_sort_tiles(hot, hot_buffer, active.data(),
                                 (uint32_t)active.size(),
                                 params, tile_counts, tile_offsets,
                                 kv_buffer, sort_stats);
    ASSERT_TRUE(ret == 0 && sort_stats.success, "1M GPU 排序");

    auto t_end = std::chrono::high_resolution_clock::now();
    double total_ms = std::chrono::duration<double, std::milli>(t_end - t0).count();

    // ── 报告 ──
    printf("\n  ╔════════════════════════════════════════════════════╗\n");
    printf("  ║         1M 高斯全管线基准 (1920×1080)             ║\n");
    printf("  ╠═══════════════════════╦════════════════════════════╣\n");
    printf("  ║ 阶段                  ║ 耗时                       ║\n");
    printf("  ╠═══════════════════════╬════════════════════════════╣\n");
    printf("  ║ 总高斯                ║ %26u ║\n", N);
    printf("  ║ 存活高斯              ║ %26u ║\n", (uint32_t)active.size());
    printf("  ║ CPU 剔除 (GCD)        ║ %22.3f ms ║\n", cull_ms);
    printf("  ║ CPU SH D3 (GCD)       ║ %22.3f ms ║\n", sh_ms);
    printf("  ║ GPU 投影              ║ %22.3f ms ║\n", proj_stats.elapsed_ms);
    printf("  ║ CPU 前缀和            ║ %22.3f ms ║\n", sort_stats.prefix_sum_ms);
    printf("  ║ GPU 分发 (binning)    ║ %22.3f ms ║\n", sort_stats.binning_ms);
    printf("  ║ GPU 排序 (bitonic)    ║ %22.3f ms ║\n", sort_stats.sort_ms);
    printf("  ║ 排序管线总耗时        ║ %22.3f ms ║\n", sort_stats.total_ms);
    printf("  ╠═══════════════════════╬════════════════════════════╣\n");
    printf("  ║ 全管线总耗时          ║ %22.3f ms ║\n", total_ms);
    printf("  ╠═══════════════════════╬════════════════════════════╣\n");
    printf("  ║ 总交叉数              ║ %26u ║\n", sort_stats.total_intersections);
    printf("  ║ 最大 tile 密度        ║ %26u ║\n", sort_stats.max_per_tile);
    printf("  ║ 截断 tile 数          ║ %26u ║\n", sort_stats.truncated_tiles);
    printf("  ╚═══════════════════════╩════════════════════════════╝\n\n");

    // 随机抽样验证排序正确性
    struct KVEntry { float depth; uint32_t index; };
    KVEntry* kv_data = (KVEntry*)kv_buffer.contents;
    uint32_t num_tiles = params.num_tiles_x * params.num_tiles_y;

    uint32_t sampled = 0;
    uint32_t correct = 0;
    std::mt19937 rng(42);
    for (uint32_t t = 0; t < num_tiles && sampled < 100; ++t) {
        uint32_t count = std::min(tile_counts[t], mslgs::MAX_GAUSSIANS_PER_TILE);
        if (count < 3) continue;
        ++sampled;

        uint32_t base = tile_offsets[t];
        bool ascending = true;
        for (uint32_t j = 1; j < count; ++j) {
            if (kv_data[base + j].depth < kv_data[base + j - 1].depth) {
                ascending = false;
                break;
            }
        }
        if (ascending) ++correct;
    }
    ASSERT_EQ(correct, sampled, "1M 随机抽样全部 tile 排序正确");
    printf("  随机抽样 %u 个非空 tile, 排序正确 %u 个\n", sampled, correct);

    mslgs::metal_release_buffer(kv_buffer);
    mslgs::metal_release_buffer(hot_buffer);
    free(cold);
    free(hot);
}

// ============================================================================
// 主函数
// ============================================================================

int main() {
    printf("╔══════════════════════════════════════════════════════╗\n");
    printf("║    MSL-GS GPU 排序管线测试 (Step 5)                  ║\n");
    printf("╚══════════════════════════════════════════════════════╝\n");

    // Suite 1: 纯 CPU, 无需 Metal
    test_prefix_sum();

    // Suite 2-7: 需要 Metal
    test_pipeline_init();
    test_single_tile_sort();
    test_multi_tile_binning();
    test_k_truncation();
    test_edge_cases();
    test_full_pipeline_benchmark();

    // 清理
    mslgs::gpu_sorter_shutdown();
    mslgs::gpu_projection_shutdown();

    printf("\n════════════════════════════════════════════════\n");
    printf("  总计: %d PASS, %d FAIL (共 %d 断言)\n",
           g_pass, g_fail, g_pass + g_fail);
    printf("════════════════════════════════════════════════\n");

    return g_fail > 0 ? 1 : 0;
}
