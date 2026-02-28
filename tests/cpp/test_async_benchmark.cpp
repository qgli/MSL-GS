/**
 * @file test_async_benchmark.cpp
 * @brief 1M 高斯异步双缓冲性能压测
 *
 * 测试内容:
 *   1. 构造 1,000,000 个随机高斯球
 *   2. 双缓冲 HotPayload (Slot[0] / Slot[1])
 *   3. 连续渲染 100 帧, 每帧略微改变 Camera 位置
 *   4. 对比: 同步 vs 异步双缓冲 的帧耗时
 *
 * 管线编排 (异步):
 *   每帧:
 *     1. renderer_async_wait_slot(slot)
 *     2. CPU 剔除 + base_color 设置 (skip SH)
 *     3. renderer_sync_base_color()
 *     4. gpu_project_gaussians() — 同步 (需要 tile_counts 回读)
 *     5. cpu_prefix_sum_exclusive()
 *     6. metal_create_buffer(kv)
 *     7. renderer_async_submit() — 异步! (bin+sort+raster 三合一)
 *     8. 立即开始下一帧
 *
 * 管线编排 (同步 — baseline):
 *   每帧:
 *     1. CPU 剔除
 *     2. gpu_project_gaussians() — 同步
 *     3. gpu_sort_tiles() — 同步
 *     4. renderer_render_frame() — 同步
 */

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <random>
#include <chrono>
#include <numeric>
#include <algorithm>

#include "mslgs/types.h"
#include "mslgs/metal_context.h"
#include "mslgs/gpu_projection.h"
#include "mslgs/gpu_sorter.h"
#include "mslgs/renderer.h"
#include "mslgs/culling.h"

// ============================================================================
// 测试框架宏
// ============================================================================

static int g_pass = 0, g_fail = 0;

#define ASSERT_TRUE(cond, msg) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; printf("  FAIL [%s:%d] %s\n", __FILE__, __LINE__, msg); } \
} while(0)

#define SUITE(name) printf("\n=== %s ===\n", name)

// ============================================================================
// Shader 路径
// ============================================================================

#ifndef MSLGS_SHADER_DIR
#error "MSLGS_SHADER_DIR must be defined"
#endif

static const std::string SHADER_DIR = MSLGS_SHADER_DIR;

// ============================================================================
// 场景参数
// ============================================================================

static const uint32_t NUM_GAUSSIANS = 1000000;
static const uint32_t IMG_W = 512;
static const uint32_t IMG_H = 512;
static const uint32_t TILE_SIZE = 16;
static const int NUM_WARMUP_FRAMES = 5;
static const int NUM_BENCH_FRAMES  = 100;

// ============================================================================
// 辅助: 构建视图矩阵 (相机在指定位置, 看向 +Z)
// ============================================================================

static void make_view_matrix(float out[16], float tx, float ty, float tz) {
    memset(out, 0, 16 * sizeof(float));
    out[0] = 1.0f;
    out[5] = 1.0f;
    out[10] = 1.0f;
    out[15] = 1.0f;
    out[3]  = tx;
    out[7]  = ty;
    out[11] = tz;
}

static mslgs::ProjectionParamsCPU make_params(
    uint32_t img_w, uint32_t img_h,
    float cam_x, float cam_y, float cam_z,
    float fov_deg = 60.0f)
{
    mslgs::ProjectionParamsCPU p{};
    make_view_matrix(p.view_matrix, cam_x, cam_y, cam_z);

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
    p.tile_size  = TILE_SIZE;
    p.num_tiles_x = (img_w + TILE_SIZE - 1) / TILE_SIZE;
    p.num_tiles_y = (img_h + TILE_SIZE - 1) / TILE_SIZE;

    memset(p.proj_matrix, 0, 16 * sizeof(float));
    p.proj_matrix[0]  = p.focal_x * 2.0f / (float)img_w;
    p.proj_matrix[5]  = p.focal_y * 2.0f / (float)img_h;
    p.proj_matrix[10] = 1.0f;
    p.proj_matrix[14] = 1.0f;
    p.proj_matrix[15] = 0.0f;

    return p;
}

static mslgs::Camera make_camera(float cam_x, float cam_y, float cam_z,
                                  uint32_t w, uint32_t h, float fov_deg = 60.0f)
{
    mslgs::Camera cam{};
    make_view_matrix(cam.view_matrix, cam_x, cam_y, cam_z);

    float fov_rad = fov_deg * 3.14159265f / 180.0f;
    float aspect = (float)w / (float)h;
    float tanHalf = tanf(fov_rad * 0.5f);
    float fx = (float)w / (2.0f * tanHalf * aspect);
    float fy = (float)h / (2.0f * tanHalf);

    memset(cam.proj_matrix, 0, 16 * sizeof(float));
    cam.proj_matrix[0]  = fx * 2.0f / (float)w;
    cam.proj_matrix[5]  = fy * 2.0f / (float)h;
    cam.proj_matrix[10] = 1.0f;
    cam.proj_matrix[14] = 1.0f;

    cam.position[0] = -cam_x;
    cam.position[1] = -cam_y;
    cam.position[2] = -cam_z;
    cam.near_clip  = 0.3f;
    cam.far_clip   = 100.0f;
    cam.width  = w;
    cam.height = h;
    return cam;
}

// ============================================================================
// 辅助: 生成 1M 随机高斯场景
// ============================================================================

static void generate_scene(mslgs::GaussianHotPayload* hot, uint32_t N) {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> pos_xy(-6.0f, 6.0f);
    std::uniform_real_distribution<float> pos_z(2.0f, 20.0f);
    std::uniform_real_distribution<float> color(0.1f, 1.0f);
    std::uniform_real_distribution<float> opacity(0.2f, 0.8f);
    std::uniform_real_distribution<float> scale(0.005f, 0.04f);

    for (uint32_t i = 0; i < N; ++i) {
        memset(&hot[i], 0, sizeof(mslgs::GaussianHotPayload));

        hot[i].position[0] = pos_xy(rng);
        hot[i].position[1] = pos_xy(rng);
        hot[i].position[2] = pos_z(rng);
        hot[i].opacity = opacity(rng);

        float s = scale(rng);
        float s2 = s * s;
        hot[i].cov3d_col1[0] = s2;
        hot[i].cov3d_col1[1] = 0.0f;
        hot[i].cov3d_col1[2] = 0.0f;
        hot[i].cov3d_col2[0] = s2;
        hot[i].cov3d_col2[1] = 0.0f;
        hot[i].cov3d_col2[2] = s2;

        hot[i].base_color[0] = color(rng);
        hot[i].base_color[1] = color(rng);
        hot[i].base_color[2] = color(rng);
    }
}

// ============================================================================
// 基准计时辅助
// ============================================================================

using Clock = std::chrono::high_resolution_clock;
using TimePoint = std::chrono::time_point<Clock>;

static double ms_since(TimePoint start) {
    auto now = Clock::now();
    return std::chrono::duration<double, std::milli>(now - start).count();
}

// ============================================================================
// main
// ============================================================================

int main() {
    printf("╔══════════════════════════════════════════════════════════╗\n");
    printf("║  MSL-GS Step 6.2 — 1M 高斯异步双缓冲性能压测          ║\n");
    printf("╚══════════════════════════════════════════════════════════╝\n");

    // ════════════════════════════════════════════════════════════════════
    // Suite 1: 管线初始化
    // ════════════════════════════════════════════════════════════════════

    SUITE("Suite 1: 管线初始化");

    auto metal_info = mslgs::metal_init();
    ASSERT_TRUE(metal_info.success, "Metal 初始化");
    printf("  设备: %s\n", metal_info.device_name.c_str());

    std::string proj_path = SHADER_DIR + "/projection.metal";
    int ret = mslgs::gpu_projection_init(proj_path.c_str());
    ASSERT_TRUE(ret == 0, "投影 shader 编译");

    std::string bin_path  = SHADER_DIR + "/binning.metal";
    std::string sort_path = SHADER_DIR + "/bitonic_sort.metal";
    ret = mslgs::gpu_sorter_init(bin_path.c_str(), sort_path.c_str());
    ASSERT_TRUE(ret == 0, "排序 shader 编译");

    ret = mslgs::renderer_async_init(SHADER_DIR.c_str());
    ASSERT_TRUE(ret == 0, "异步渲染管线初始化");

    // ════════════════════════════════════════════════════════════════════
    // Suite 2: 场景构建 + 双缓冲 HotPayload
    // ════════════════════════════════════════════════════════════════════

    SUITE("Suite 2: 场景构建 (1M 高斯, 双缓冲)");

    const size_t alloc_size = (size_t)NUM_GAUSSIANS * sizeof(mslgs::GaussianHotPayload);
    printf("  每 Slot 分配: %.1f MB\n", alloc_size / (1024.0 * 1024.0));

    mslgs::GaussianHotPayload* hot[2];
    mslgs::MetalBuffer hot_buf[2];

    for (int s = 0; s < 2; ++s) {
        hot[s] = (mslgs::GaussianHotPayload*)aligned_alloc(128, alloc_size);
        ASSERT_TRUE(hot[s] != nullptr, "HotPayload 分配");
    }

    // 生成场景到 Slot 0, 复制到 Slot 1
    generate_scene(hot[0], NUM_GAUSSIANS);
    memcpy(hot[1], hot[0], alloc_size);

    printf("  场景生成完成: %u 个高斯\n", NUM_GAUSSIANS);

    // 绑定 Metal Buffer
    for (int s = 0; s < 2; ++s) {
        ret = mslgs::metal_bind_hot_payload(hot[s], NUM_GAUSSIANS, hot_buf[s]);
        ASSERT_TRUE(ret == 0, "Metal Buffer 绑定");
    }
    printf("  双缓冲绑定完成: Slot[0]=%s, Slot[1]=%s\n",
           hot_buf[0].is_no_copy ? "零拷贝" : "拷贝",
           hot_buf[1].is_no_copy ? "零拷贝" : "拷贝");

    // ════════════════════════════════════════════════════════════════════
    // Suite 3: 同步基线 (Sync Baseline)
    // ════════════════════════════════════════════════════════════════════

    SUITE("Suite 3: 同步基线 (单缓冲, 全阻塞)");

    // 渲染配置
    mslgs::RendererConfig render_config;
    render_config.width     = IMG_W;
    render_config.height    = IMG_H;
    render_config.bg_r      = 0.02f;
    render_config.bg_g      = 0.02f;
    render_config.bg_b      = 0.05f;
    render_config.tile_size = TILE_SIZE;

    mslgs::CullingConfig cull_config;
    cull_config.near_clip = 0.3f;
    cull_config.far_clip  = 100.0f;
    cull_config.enable_frustum = true;
    cull_config.enable_opacity = false;

    // 预热
    printf("  预热 %d 帧...\n", NUM_WARMUP_FRAMES);
    for (int f = 0; f < NUM_WARMUP_FRAMES; ++f) {
        float angle = f * 0.05f;
        float cam_x = 1.5f * sinf(angle);
        float cam_z = 0.5f * cosf(angle);

        auto params = make_params(IMG_W, IMG_H, cam_x, 0, cam_z);
        params.num_gaussians = NUM_GAUSSIANS;
        auto camera = make_camera(cam_x, 0, cam_z, IMG_W, IMG_H);

        std::vector<uint32_t> active_indices;
        mslgs::CullingStats cull_stats;
        mslgs::frustum_cull(hot[0], NUM_GAUSSIANS, camera, cull_config,
                            active_indices, cull_stats);

        mslgs::GPUProjectionStats proj_stats;
        std::vector<uint32_t> tile_counts;
        mslgs::gpu_project_gaussians(hot[0], hot_buf[0],
                                     active_indices.data(), (uint32_t)active_indices.size(),
                                     params, tile_counts, proj_stats);

        std::vector<uint32_t> tile_offsets;
        mslgs::MetalBuffer kv_buffer{};
        mslgs::GPUSorterStats sort_stats;
        mslgs::gpu_sort_tiles(hot[0], hot_buf[0],
                              active_indices.data(), (uint32_t)active_indices.size(),
                              params, tile_counts, tile_offsets, kv_buffer, sort_stats);

        mslgs::RendererStats rend_stats;
        mslgs::renderer_render_frame(hot_buf[0], tile_offsets, tile_counts,
                                     kv_buffer, render_config, rend_stats);

        mslgs::metal_release_buffer(kv_buffer);
    }

    // 同步基线测量
    printf("  同步渲染 %d 帧...\n", NUM_BENCH_FRAMES);
    std::vector<double> sync_frame_times;
    sync_frame_times.reserve(NUM_BENCH_FRAMES);

    for (int f = 0; f < NUM_BENCH_FRAMES; ++f) {
        auto frame_start = Clock::now();

        float angle = (f + NUM_WARMUP_FRAMES) * 0.05f;
        float cam_x = 1.5f * sinf(angle);
        float cam_z = 0.5f * cosf(angle);

        auto params = make_params(IMG_W, IMG_H, cam_x, 0, cam_z);
        params.num_gaussians = NUM_GAUSSIANS;
        auto camera = make_camera(cam_x, 0, cam_z, IMG_W, IMG_H);

        // CPU 剔除
        std::vector<uint32_t> active_indices;
        mslgs::CullingStats cull_stats;
        mslgs::frustum_cull(hot[0], NUM_GAUSSIANS, camera, cull_config,
                            active_indices, cull_stats);

        // GPU 投影 (同步)
        mslgs::GPUProjectionStats proj_stats;
        std::vector<uint32_t> tile_counts;
        mslgs::gpu_project_gaussians(hot[0], hot_buf[0],
                                     active_indices.data(), (uint32_t)active_indices.size(),
                                     params, tile_counts, proj_stats);

        // GPU 排序 (同步)
        std::vector<uint32_t> tile_offsets;
        mslgs::MetalBuffer kv_buffer{};
        mslgs::GPUSorterStats sort_stats;
        mslgs::gpu_sort_tiles(hot[0], hot_buf[0],
                              active_indices.data(), (uint32_t)active_indices.size(),
                              params, tile_counts, tile_offsets, kv_buffer, sort_stats);

        // GPU 光栅化 (同步)
        mslgs::RendererStats rend_stats;
        mslgs::renderer_render_frame(hot_buf[0], tile_offsets, tile_counts,
                                     kv_buffer, render_config, rend_stats);

        double frame_ms = ms_since(frame_start);
        sync_frame_times.push_back(frame_ms);

        mslgs::metal_release_buffer(kv_buffer);

        if (f == 0) {
            printf("  Frame 0: cull=%u/%u (%.1f%%), proj=%.2fms, sort=%.2fms, "
                   "raster=%.2fms, total=%.2fms\n",
                   cull_stats.survived_count, NUM_GAUSSIANS,
                   cull_stats.survival_rate(),
                   proj_stats.elapsed_ms,
                   sort_stats.total_ms,
                   rend_stats.rasterize_ms,
                   frame_ms);
        }
    }

    // 同步统计
    double sync_avg = std::accumulate(sync_frame_times.begin(), sync_frame_times.end(), 0.0)
                      / sync_frame_times.size();
    double sync_min = *std::min_element(sync_frame_times.begin(), sync_frame_times.end());
    double sync_max = *std::max_element(sync_frame_times.begin(), sync_frame_times.end());

    printf("\n  ── 同步基线结果 ──\n");
    printf("  平均: %.2f ms/frame (%.1f FPS)\n", sync_avg, 1000.0 / sync_avg);
    printf("  最小: %.2f ms   最大: %.2f ms\n", sync_min, sync_max);

    // ════════════════════════════════════════════════════════════════════
    // Suite 4: 异步双缓冲测量
    // ════════════════════════════════════════════════════════════════════

    SUITE("Suite 4: 异步双缓冲 (bin+sort+raster 三合一, 无阻塞提交)");

    // 预热
    printf("  预热 %d 帧...\n", NUM_WARMUP_FRAMES);
    for (int f = 0; f < NUM_WARMUP_FRAMES; ++f) {
        int slot = f % 2;
        float angle = f * 0.05f;
        float cam_x = 1.5f * sinf(angle);
        float cam_z = 0.5f * cosf(angle);

        mslgs::renderer_async_wait_slot(slot);

        auto params = make_params(IMG_W, IMG_H, cam_x, 0, cam_z);
        params.num_gaussians = NUM_GAUSSIANS;
        auto camera = make_camera(cam_x, 0, cam_z, IMG_W, IMG_H);

        std::vector<uint32_t> active_indices;
        mslgs::CullingStats cull_stats;
        mslgs::frustum_cull(hot[slot], NUM_GAUSSIANS, camera, cull_config,
                            active_indices, cull_stats);

        mslgs::renderer_sync_base_color(hot[slot], hot_buf[slot],
                                        active_indices.data(), (uint32_t)active_indices.size());

        mslgs::GPUProjectionStats proj_stats;
        std::vector<uint32_t> tile_counts;
        mslgs::gpu_project_gaussians(hot[slot], hot_buf[slot],
                                     active_indices.data(), (uint32_t)active_indices.size(),
                                     params, tile_counts, proj_stats);

        std::vector<uint32_t> tile_offsets;
        uint32_t total_intersections = mslgs::cpu_prefix_sum_exclusive(tile_counts, tile_offsets);

        mslgs::MetalBuffer kv_buffer{};
        if (total_intersections > 0) {
            mslgs::metal_create_buffer((size_t)total_intersections * 8, kv_buffer);
        }

        mslgs::AsyncRenderStats async_stats;
        mslgs::renderer_async_submit(
            hot_buf[slot], active_indices.data(), (uint32_t)active_indices.size(),
            params, tile_counts, tile_offsets, total_intersections,
            kv_buffer, render_config, slot, async_stats);

        // NOTE: kv_buffer 必须在 GPU 完成后才能释放
        // 预热阶段直接等待
        mslgs::renderer_async_wait_slot(slot);
        if (kv_buffer.handle) mslgs::metal_release_buffer(kv_buffer);
    }

    // 异步双缓冲测量
    printf("  异步渲染 %d 帧...\n", NUM_BENCH_FRAMES);
    std::vector<double> async_frame_times;
    async_frame_times.reserve(NUM_BENCH_FRAMES);
    std::vector<double> async_wait_times;
    async_wait_times.reserve(NUM_BENCH_FRAMES);

    // 每 slot 持有一个 KV buffer (双缓冲)
    mslgs::MetalBuffer kv_buf_slot[2] = {};

    for (int f = 0; f < NUM_BENCH_FRAMES; ++f) {
        auto frame_start = Clock::now();

        int slot = f % 2;
        float angle = (f + NUM_WARMUP_FRAMES * 2) * 0.05f;
        float cam_x = 1.5f * sinf(angle);
        float cam_z = 0.5f * cosf(angle);

        // ── CPU Wait: 等待 Slot 可用 ──
        auto wait_start = Clock::now();
        mslgs::renderer_async_wait_slot(slot);
        double wait_ms = ms_since(wait_start);
        async_wait_times.push_back(wait_ms);

        // 释放此 slot 上一轮的 KV buffer
        if (kv_buf_slot[slot].handle) {
            mslgs::metal_release_buffer(kv_buf_slot[slot]);
            kv_buf_slot[slot] = {};
        }

        // ── CPU 剔除 ──
        auto params = make_params(IMG_W, IMG_H, cam_x, 0, cam_z);
        params.num_gaussians = NUM_GAUSSIANS;
        auto camera = make_camera(cam_x, 0, cam_z, IMG_W, IMG_H);

        std::vector<uint32_t> active_indices;
        mslgs::CullingStats cull_stats;
        mslgs::frustum_cull(hot[slot], NUM_GAUSSIANS, camera, cull_config,
                            active_indices, cull_stats);

        // ── base_color 同步 ──
        mslgs::renderer_sync_base_color(hot[slot], hot_buf[slot],
                                        active_indices.data(), (uint32_t)active_indices.size());

        // ── GPU 投影 (同步 — 需要 tile_counts 回读) ──
        mslgs::GPUProjectionStats proj_stats;
        std::vector<uint32_t> tile_counts;
        mslgs::gpu_project_gaussians(hot[slot], hot_buf[slot],
                                     active_indices.data(), (uint32_t)active_indices.size(),
                                     params, tile_counts, proj_stats);

        // ── CPU 前缀和 ──
        std::vector<uint32_t> tile_offsets;
        uint32_t total_intersections = mslgs::cpu_prefix_sum_exclusive(tile_counts, tile_offsets);

        // ── 分配此 slot 的 KV Buffer ──
        if (total_intersections > 0) {
            mslgs::metal_create_buffer((size_t)total_intersections * 8, kv_buf_slot[slot]);
        }

        // ── 异步提交: bin+sort+raster (不阻塞!) ──
        mslgs::AsyncRenderStats async_stats;
        mslgs::renderer_async_submit(
            hot_buf[slot], active_indices.data(), (uint32_t)active_indices.size(),
            params, tile_counts, tile_offsets, total_intersections,
            kv_buf_slot[slot], render_config, slot, async_stats);

        double frame_ms = ms_since(frame_start);
        async_frame_times.push_back(frame_ms);

        if (f == 0) {
            printf("  Frame 0: cull=%u/%u (%.1f%%), proj=%.2fms, "
                   "submit=%.2fms, wait=%.2fms, total=%.2fms\n",
                   cull_stats.survived_count, NUM_GAUSSIANS,
                   cull_stats.survival_rate(),
                   proj_stats.elapsed_ms,
                   async_stats.submit_ms,
                   wait_ms,
                   frame_ms);
        }
    }

    // Flush: 等待所有 in-flight GPU 工作
    mslgs::renderer_async_flush();

    // 释放 slot KV buffers
    for (int s = 0; s < 2; ++s) {
        if (kv_buf_slot[s].handle) mslgs::metal_release_buffer(kv_buf_slot[s]);
    }

    // 异步统计
    double async_avg = std::accumulate(async_frame_times.begin(), async_frame_times.end(), 0.0)
                       / async_frame_times.size();
    double async_min = *std::min_element(async_frame_times.begin(), async_frame_times.end());
    double async_max = *std::max_element(async_frame_times.begin(), async_frame_times.end());
    double wait_avg  = std::accumulate(async_wait_times.begin(), async_wait_times.end(), 0.0)
                       / async_wait_times.size();

    printf("\n  ── 异步双缓冲结果 ──\n");
    printf("  平均: %.2f ms/frame (%.1f FPS)\n", async_avg, 1000.0 / async_avg);
    printf("  最小: %.2f ms   最大: %.2f ms\n", async_min, async_max);
    printf("  平均 fence 等待: %.2f ms\n", wait_avg);

    // ════════════════════════════════════════════════════════════════════
    // Suite 5: 对比与总结
    // ════════════════════════════════════════════════════════════════════

    SUITE("Suite 5: 同步 vs 异步 性能对比");

    double speedup = sync_avg / async_avg;
    double saved_ms = sync_avg - async_avg;

    printf("\n  ┌─────────────────┬────────────┬────────────┐\n");
    printf("  │     模式        │ ms/frame   │    FPS     │\n");
    printf("  ├─────────────────┼────────────┼────────────┤\n");
    printf("  │  同步 (全阻塞)  │  %8.2f  │  %8.1f  │\n", sync_avg, 1000.0 / sync_avg);
    printf("  │  异步 (双缓冲)  │  %8.2f  │  %8.1f  │\n", async_avg, 1000.0 / async_avg);
    printf("  ├─────────────────┼────────────┼────────────┤\n");
    printf("  │  加速比          │      %.2fx │  +%.1f FPS │\n",
           speedup, 1000.0 / async_avg - 1000.0 / sync_avg);
    printf("  │  每帧节省        │   %+.2f ms │            │\n", -saved_ms);
    printf("  └─────────────────┴────────────┴────────────┘\n");

    ASSERT_TRUE(speedup > 1.0, "异步模式应快于同步模式");
    ASSERT_TRUE(async_avg < sync_avg, "异步平均帧时间 < 同步");

    // ════════════════════════════════════════════════════════════════════
    // 清理
    // ════════════════════════════════════════════════════════════════════

    mslgs::renderer_async_shutdown();
    mslgs::gpu_sorter_shutdown();
    mslgs::gpu_projection_shutdown();

    for (int s = 0; s < 2; ++s) {
        mslgs::metal_release_buffer(hot_buf[s]);
        free(hot[s]);
    }

    // ════════════════════════════════════════════════════════════════════
    // 总结
    // ════════════════════════════════════════════════════════════════════

    printf("\n══════════════════════════════════════════════════════════\n");
    printf("  异步双缓冲压测结果: PASS=%d  FAIL=%d\n", g_pass, g_fail);
    printf("══════════════════════════════════════════════════════════\n");

    return g_fail > 0 ? 1 : 0;
}
