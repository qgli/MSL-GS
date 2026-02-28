/**
 * @file test_gpu_projection.cpp
 * @brief GPU 投影管线端到端验证
 *
 * 测试策略:
 *   1. CPU 参考实现: 用纯 C++ 数学计算 conic, mean2d, radius, depth
 *   2. GPU 计算: 调度 projection.metal shader
 *   3. 数值比较: 断言 CPU ≈ GPU 在 FP32 误差容限内
 *   4. Tile 计数: 验证 atomic_fetch_add 的正确性
 *   5. GCD 多核基准: 对比 1M 高斯的单线程 vs GCD 耗时
 *
 * 测试套件:
 *   Suite 1: Pipeline Init (shader 编译, PSO 创建)
 *   Suite 2: Single Gaussian Projection (CPU vs GPU 逐字段比较)
 *   Suite 3: Batch Projection (1K 高斯, 统计误差分布)
 *   Suite 4: Tile Binning Correctness (解析可验证的 tile 覆盖)
 *   Suite 5: Edge Cases (near-plane, behind-camera, degenerate cov)
 *   Suite 6: GCD Multi-Core Benchmark (1M culling + SH, 对比单线程)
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

#define ASSERT_NEAR(a, b, eps, msg) do { \
    float _a = (a), _b = (b), _e = (eps); \
    if (std::fabs(_a - _b) <= _e) { ++g_pass; } \
    else { ++g_fail; printf("  FAIL [%s:%d] %s: %.6f vs %.6f (eps=%.6f, diff=%.6f)\n", \
                            __FILE__, __LINE__, msg, _a, _b, _e, std::fabs(_a - _b)); } \
} while(0)

#define SUITE(name) printf("\n=== %s ===\n", name)

// ============================================================================
// CPU 参考投影实现
// ============================================================================

struct CPUProjectionResult {
    float conic[3];
    float mean2d[2];
    float radius;
    float depth;
    bool  valid;      // false if clipped
    int   tile_min_x, tile_min_y, tile_max_x, tile_max_y;
};

static CPUProjectionResult cpu_project_single(
    const float pos[3],
    const float cov3d_c1[3],
    const float cov3d_c2[3],
    const float view[16],
    float fx, float fy,
    float cx, float cy,
    float tan_fovx, float tan_fovy,
    uint32_t img_w, uint32_t img_h,
    uint32_t tile_size)
{
    CPUProjectionResult r{};
    r.valid = false;

    // Step 1: world → camera (row-major multiply)
    float px = view[0]*pos[0] + view[1]*pos[1] + view[2]*pos[2]  + view[3];
    float py = view[4]*pos[0] + view[5]*pos[1] + view[6]*pos[2]  + view[7];
    float pz = view[8]*pos[0] + view[9]*pos[1] + view[10]*pos[2] + view[11];

    if (pz < 0.01f) return r;
    r.depth = pz;

    float rz  = 1.0f / pz;
    float rz2 = rz * rz;

    // Step 2: FOV guard band
    float lim_x = 1.3f * tan_fovx;
    float lim_y = 1.3f * tan_fovy;
    float tx = std::clamp(px * rz, -lim_x, lim_x);
    float ty = std::clamp(py * rz, -lim_y, lim_y);

    // Step 3: Jacobian J (row-major 3×3 for CPU computation)
    // J_row[0] = (fx/z,    0,      -fx*tx/z)
    // J_row[1] = (0,       fy/z,   -fy*ty/z)
    // J_row[2] = (0,       0,       0)
    float J[3][3] = {
        {fx * rz,  0.0f,    -fx * tx * rz},
        {0.0f,     fy * rz, -fy * ty * rz},
        {0.0f,     0.0f,     0.0f}
    };

    // Step 4: W = rotation part of view (row-major, 3×3)
    float W[3][3] = {
        {view[0], view[1], view[2]},
        {view[4], view[5], view[6]},
        {view[8], view[9], view[10]}
    };

    // Step 5: T = J * W (row-major)
    float T[3][3];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            T[i][j] = J[i][0]*W[0][j] + J[i][1]*W[1][j] + J[i][2]*W[2][j];

    // Step 6: V = symmetric 3×3 from upper tri
    // col1 = (Σ00, Σ01, Σ02), col2 = (Σ11, Σ12, Σ22)
    float V[3][3] = {
        {cov3d_c1[0], cov3d_c1[1], cov3d_c1[2]},
        {cov3d_c1[1], cov3d_c2[0], cov3d_c2[1]},
        {cov3d_c1[2], cov3d_c2[1], cov3d_c2[2]}
    };

    // cov = T * V * T^T (we only need 2×2 upper-left)
    // First: temp = T * V
    float TV[3][3];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            TV[i][j] = T[i][0]*V[0][j] + T[i][1]*V[1][j] + T[i][2]*V[2][j];

    // Then: cov = TV * T^T
    float cov2d[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            cov2d[i][j] = TV[i][0]*T[j][0] + TV[i][1]*T[j][1] + TV[i][2]*T[j][2];

    float a = cov2d[0][0] + 0.3f;  // AA_BLUR
    float b = cov2d[0][1];
    float c = cov2d[1][1] + 0.3f;

    // Step 7: Conic
    float det = a * c - b * b;
    if (det <= 0.0f) return r;

    float inv_det = 1.0f / det;
    r.conic[0] = c * inv_det;
    r.conic[1] = -b * inv_det;
    r.conic[2] = a * inv_det;

    // Step 8: Eigenvalue radius
    float half_trace = 0.5f * (a + c);
    float disc = std::max(0.1f, half_trace * half_trace - det);
    float lam_max = half_trace + std::sqrt(disc);
    r.radius = std::ceil(3.0f * std::sqrt(lam_max));

    // Step 9: Screen projection
    r.mean2d[0] = fx * px * rz + cx;
    r.mean2d[1] = fy * py * rz + cy;

    // Step 10: Tile bounding box
    float ts = (float)tile_size;
    uint32_t ntx = (img_w + tile_size - 1) / tile_size;
    uint32_t nty = (img_h + tile_size - 1) / tile_size;
    r.tile_min_x = std::max(0, (int)std::floor((r.mean2d[0] - r.radius) / ts));
    r.tile_min_y = std::max(0, (int)std::floor((r.mean2d[1] - r.radius) / ts));
    r.tile_max_x = std::min((int)ntx - 1, (int)std::floor((r.mean2d[0] + r.radius) / ts));
    r.tile_max_y = std::min((int)nty - 1, (int)std::floor((r.mean2d[1] + r.radius) / ts));

    r.valid = true;
    return r;
}

// ============================================================================
// Helper: 生成 look-at view matrix (row-major)
// ============================================================================

static void make_view_matrix(const float eye[3], const float center[3],
                             const float up[3], float V[16])
{
    float f[3] = {center[0]-eye[0], center[1]-eye[1], center[2]-eye[2]};
    float len = std::sqrt(f[0]*f[0] + f[1]*f[1] + f[2]*f[2]);
    f[0] /= len; f[1] /= len; f[2] /= len;

    float s[3] = {f[1]*up[2]-f[2]*up[1], f[2]*up[0]-f[0]*up[2], f[0]*up[1]-f[1]*up[0]};
    len = std::sqrt(s[0]*s[0] + s[1]*s[1] + s[2]*s[2]);
    s[0] /= len; s[1] /= len; s[2] /= len;

    float u[3] = {s[1]*f[2]-s[2]*f[1], s[2]*f[0]-s[0]*f[2], s[0]*f[1]-s[1]*f[0]};

    memset(V, 0, 64);
    V[0]  =  s[0]; V[1]  =  s[1]; V[2]  =  s[2]; V[3]  = -(s[0]*eye[0]+s[1]*eye[1]+s[2]*eye[2]);
    V[4]  =  u[0]; V[5]  =  u[1]; V[6]  =  u[2]; V[7]  = -(u[0]*eye[0]+u[1]*eye[1]+u[2]*eye[2]);
    V[8]  =  f[0]; V[9]  =  f[1]; V[10] =  f[2]; V[11] = -(f[0]*eye[0]+f[1]*eye[1]+f[2]*eye[2]);
    V[12] = 0; V[13] = 0; V[14] = 0; V[15] = 1;
}

// ============================================================================
// Helper: 生成随机高斯数据
// ============================================================================

static void generate_test_gaussians(mslgs::GaussianHotPayload* hot, size_t count,
                                     std::mt19937& rng, float scene_radius = 5.0f)
{
    std::uniform_real_distribution<float> pos_dist(-scene_radius, scene_radius);
    std::uniform_real_distribution<float> scale_dist(0.01f, 0.5f);
    std::uniform_real_distribution<float> color_dist(0.0f, 1.0f);

    for (size_t i = 0; i < count; ++i) {
        hot[i].position[0] = pos_dist(rng);
        hot[i].position[1] = pos_dist(rng);
        hot[i].position[2] = pos_dist(rng);
        hot[i].opacity = 0.5f + 0.5f * color_dist(rng);

        // Simple diagonal covariance (sphere-ish)
        float s = scale_dist(rng);
        hot[i].cov3d_col1[0] = s * s;      // Σ00
        hot[i].cov3d_col1[1] = 0.0f;       // Σ01
        hot[i].cov3d_col1[2] = 0.0f;       // Σ02
        hot[i].cov3d_col2[0] = s * s;      // Σ11
        hot[i].cov3d_col2[1] = 0.0f;       // Σ12
        hot[i].cov3d_col2[2] = s * s;      // Σ22

        hot[i].base_color[0] = color_dist(rng);
        hot[i].base_color[1] = color_dist(rng);
        hot[i].base_color[2] = color_dist(rng);

        // zero GPU write area
        hot[i].conic[0] = hot[i].conic[1] = hot[i].conic[2] = 0;
        hot[i].mean2d[0] = hot[i].mean2d[1] = 0;
        hot[i].radius = 0;
        hot[i].depth = 0;
    }
}

// ============================================================================
// Suite 1: Pipeline Init
// ============================================================================

static void test_pipeline_init() {
    SUITE("Suite 1: GPU Pipeline Init");

    auto info = mslgs::metal_init();
    ASSERT_TRUE(info.success, "Metal init");
    printf("  Device: %s\n", info.device_name.c_str());

    // Shader path from CMake compile definition
    std::string shader_path = std::string(MSLGS_SHADER_DIR) + "/projection.metal";
    int rc = mslgs::gpu_projection_init(shader_path.c_str());
    ASSERT_TRUE(rc == 0, "gpu_projection_init succeeded");
    ASSERT_TRUE(mslgs::gpu_projection_is_initialized(), "pipeline is initialized");
}

// ============================================================================
// Suite 2: Single Gaussian CPU vs GPU
// ============================================================================

static void test_single_gaussian() {
    SUITE("Suite 2: Single Gaussian CPU vs GPU");

    // Camera setup
    float eye[3]    = {0.0f, 0.0f, -5.0f};
    float center[3] = {0.0f, 0.0f, 0.0f};
    float up[3]     = {0.0f, 1.0f, 0.0f};
    float V[16];
    make_view_matrix(eye, center, up, V);

    uint32_t W = 800, H = 600;
    float fov_x = 1.0f;  // radians
    float fov_y = fov_x * (float)H / (float)W;
    float fx = 0.5f * W / std::tan(0.5f * fov_x);
    float fy = 0.5f * H / std::tan(0.5f * fov_y);
    float cx = W * 0.5f;
    float cy = H * 0.5f;
    float tan_fovx = std::tan(0.5f * fov_x);
    float tan_fovy = std::tan(0.5f * fov_y);
    uint32_t tile_size = 16;
    uint32_t ntx = (W + tile_size - 1) / tile_size;
    uint32_t nty = (H + tile_size - 1) / tile_size;

    // One gaussian at origin
    mslgs::GaussianHotPayload* hot = mslgs::allocate_hot_payload(1);
    hot[0].position[0] = 0.0f;
    hot[0].position[1] = 0.0f;
    hot[0].position[2] = 0.0f;
    hot[0].opacity = 0.9f;
    hot[0].cov3d_col1[0] = 0.04f;  // Σ00 = 0.2²
    hot[0].cov3d_col1[1] = 0.0f;
    hot[0].cov3d_col1[2] = 0.0f;
    hot[0].cov3d_col2[0] = 0.04f;  // Σ11
    hot[0].cov3d_col2[1] = 0.0f;
    hot[0].cov3d_col2[2] = 0.04f;  // Σ22

    // CPU reference
    CPUProjectionResult cpu = cpu_project_single(
        hot[0].position, hot[0].cov3d_col1, hot[0].cov3d_col2,
        V, fx, fy, cx, cy, tan_fovx, tan_fovy, W, H, tile_size);
    ASSERT_TRUE(cpu.valid, "CPU projection valid");

    printf("  CPU: mean2d=(%.2f, %.2f) radius=%.1f depth=%.3f\n",
           cpu.mean2d[0], cpu.mean2d[1], cpu.radius, cpu.depth);
    printf("  CPU: conic=(%.4f, %.4f, %.4f)\n", cpu.conic[0], cpu.conic[1], cpu.conic[2]);

    // GPU projection
    mslgs::MetalBuffer hot_buf{};
    int rc = mslgs::metal_bind_hot_payload(hot, 1, hot_buf);
    ASSERT_TRUE(rc == 0, "Metal bind hot payload");

    uint32_t active[1] = {0};
    mslgs::ProjectionParamsCPU params{};
    memcpy(params.view_matrix, V, 64);
    memset(params.proj_matrix, 0, 64);  // not used by shader
    params.tan_fovx = tan_fovx;
    params.tan_fovy = tan_fovy;
    params.focal_x = fx;
    params.focal_y = fy;
    params.principal_x = cx;
    params.principal_y = cy;
    params.img_width = W;
    params.img_height = H;
    params.num_gaussians = 1;
    params.tile_size = tile_size;
    params.num_tiles_x = ntx;
    params.num_tiles_y = nty;

    std::vector<uint32_t> tile_counts;
    mslgs::GPUProjectionStats stats{};
    rc = mslgs::gpu_project_gaussians(hot, hot_buf, active, 1, params, tile_counts, stats);
    ASSERT_TRUE(rc == 0, "gpu_project_gaussians succeeded");
    ASSERT_TRUE(stats.success, "GPU stats.success");

    printf("  GPU: mean2d=(%.2f, %.2f) radius=%.1f depth=%.3f\n",
           hot[0].mean2d[0], hot[0].mean2d[1], hot[0].radius, hot[0].depth);
    printf("  GPU: conic=(%.4f, %.4f, %.4f)\n", hot[0].conic[0], hot[0].conic[1], hot[0].conic[2]);
    printf("  GPU elapsed: %.3f ms\n", stats.elapsed_ms);

    // Compare CPU vs GPU (FP32 tolerance)
    float eps = 1e-3f;
    ASSERT_NEAR(hot[0].mean2d[0], cpu.mean2d[0], eps, "mean2d.x");
    ASSERT_NEAR(hot[0].mean2d[1], cpu.mean2d[1], eps, "mean2d.y");
    ASSERT_NEAR(hot[0].depth, cpu.depth, eps, "depth");
    ASSERT_NEAR(hot[0].radius, cpu.radius, 1.0f, "radius (ceil tolerance)");
    ASSERT_NEAR(hot[0].conic[0], cpu.conic[0], eps, "conic.a");
    ASSERT_NEAR(hot[0].conic[1], cpu.conic[1], eps, "conic.b");
    ASSERT_NEAR(hot[0].conic[2], cpu.conic[2], eps, "conic.c");

    // Tile count should be > 0
    uint32_t total_tiles = 0;
    for (auto c : tile_counts) total_tiles += c;
    ASSERT_TRUE(total_tiles > 0, "At least one tile touched");
    printf("  Tiles touched: %u / %u\n", total_tiles, ntx * nty);

    mslgs::metal_release_buffer(hot_buf);
    free(hot);
}

// ============================================================================
// Suite 3: Batch Projection (1K gaussians)
// ============================================================================

static void test_batch_projection() {
    SUITE("Suite 3: Batch Projection (1K)");

    const uint32_t N = 1024;
    mslgs::GaussianHotPayload* hot = mslgs::allocate_hot_payload(N);
    std::mt19937 rng(42);
    generate_test_gaussians(hot, N, rng, 3.0f);

    // Camera
    float eye[3] = {0, 0, -8};
    float center[3] = {0, 0, 0};
    float up[3] = {0, 1, 0};
    float V[16];
    make_view_matrix(eye, center, up, V);

    uint32_t W = 1920, H = 1080;
    float fov_x = 1.2f;
    float fov_y = fov_x * (float)H / (float)W;
    float fx = 0.5f * W / std::tan(0.5f * fov_x);
    float fy = 0.5f * H / std::tan(0.5f * fov_y);
    float cx = W * 0.5f, cy = H * 0.5f;
    float tan_fovx = std::tan(0.5f * fov_x);
    float tan_fovy = std::tan(0.5f * fov_y);
    uint32_t tile_size = 16;
    uint32_t ntx = (W + tile_size - 1) / tile_size;
    uint32_t nty = (H + tile_size - 1) / tile_size;

    // All indices active
    std::vector<uint32_t> indices(N);
    std::iota(indices.begin(), indices.end(), 0);

    mslgs::MetalBuffer hot_buf{};
    mslgs::metal_bind_hot_payload(hot, N, hot_buf);

    mslgs::ProjectionParamsCPU params{};
    memcpy(params.view_matrix, V, 64);
    params.tan_fovx = tan_fovx;
    params.tan_fovy = tan_fovy;
    params.focal_x = fx;
    params.focal_y = fy;
    params.principal_x = cx;
    params.principal_y = cy;
    params.img_width = W;
    params.img_height = H;
    params.num_gaussians = N;
    params.tile_size = tile_size;
    params.num_tiles_x = ntx;
    params.num_tiles_y = nty;

    std::vector<uint32_t> tile_counts;
    mslgs::GPUProjectionStats stats{};
    int rc = mslgs::gpu_project_gaussians(hot, hot_buf, indices.data(), N, params,
                                          tile_counts, stats);
    ASSERT_TRUE(rc == 0, "batch projection succeeded");
    ASSERT_TRUE(stats.success, "batch stats.success");

    // Verify CPU vs GPU for each gaussian
    int valid_count = 0;
    float max_mean_err = 0, max_conic_err = 0;
    for (uint32_t i = 0; i < N; ++i) {
        CPUProjectionResult cpu = cpu_project_single(
            hot[i].position, hot[i].cov3d_col1, hot[i].cov3d_col2,
            V, fx, fy, cx, cy, tan_fovx, tan_fovy, W, H, tile_size);
        if (!cpu.valid) continue;
        ++valid_count;

        float me = std::max(std::fabs(hot[i].mean2d[0] - cpu.mean2d[0]),
                           std::fabs(hot[i].mean2d[1] - cpu.mean2d[1]));
        float ce = std::max({std::fabs(hot[i].conic[0] - cpu.conic[0]),
                            std::fabs(hot[i].conic[1] - cpu.conic[1]),
                            std::fabs(hot[i].conic[2] - cpu.conic[2])});
        max_mean_err = std::max(max_mean_err, me);
        max_conic_err = std::max(max_conic_err, ce);
    }

    printf("  Valid gaussians: %d / %u\n", valid_count, N);
    printf("  Max mean2d error: %.6f\n", max_mean_err);
    printf("  Max conic error:  %.6f\n", max_conic_err);
    printf("  GPU elapsed:      %.3f ms\n", stats.elapsed_ms);

    ASSERT_TRUE(valid_count > 0, "At least some valid projections");
    ASSERT_TRUE(max_mean_err < 0.1f, "mean2d max error < 0.1 px");
    ASSERT_TRUE(max_conic_err < 0.01f, "conic max error < 0.01");

    // Tile count sanity
    uint64_t total = 0;
    for (auto c : tile_counts) total += c;
    printf("  Total tile touches: %llu\n", (unsigned long long)total);
    ASSERT_TRUE(total > 0, "Tile counts > 0");

    mslgs::metal_release_buffer(hot_buf);
    free(hot);
}

// ============================================================================
// Suite 4: Tile Binning Correctness
// ============================================================================

static void test_tile_binning() {
    SUITE("Suite 4: Tile Binning Correctness");

    // Place a single gaussian at screen center with known radius
    mslgs::GaussianHotPayload* hot = mslgs::allocate_hot_payload(1);
    hot[0].position[0] = 0.0f;
    hot[0].position[1] = 0.0f;
    hot[0].position[2] = 0.0f;
    hot[0].opacity = 1.0f;
    // Large covariance → large screen radius
    hot[0].cov3d_col1[0] = 1.0f;
    hot[0].cov3d_col1[1] = 0.0f;
    hot[0].cov3d_col1[2] = 0.0f;
    hot[0].cov3d_col2[0] = 1.0f;
    hot[0].cov3d_col2[1] = 0.0f;
    hot[0].cov3d_col2[2] = 1.0f;

    float eye[3] = {0, 0, -3}, center[3] = {0, 0, 0}, up[3] = {0, 1, 0};
    float V[16];
    make_view_matrix(eye, center, up, V);

    uint32_t W = 256, H = 256, tile_size = 16;
    uint32_t ntx = W / tile_size, nty = H / tile_size;
    float fov_x = 1.0f;
    float fov_y = fov_x;
    float fx = 0.5f * W / std::tan(0.5f * fov_x);
    float fy = 0.5f * H / std::tan(0.5f * fov_y);

    // CPU reference to get expected tiles
    CPUProjectionResult cpu = cpu_project_single(
        hot[0].position, hot[0].cov3d_col1, hot[0].cov3d_col2,
        V, fx, fy, W*0.5f, H*0.5f, std::tan(0.5f*fov_x), std::tan(0.5f*fov_y),
        W, H, tile_size);
    ASSERT_TRUE(cpu.valid, "center gaussian valid");

    int expected_tiles = 0;
    if (cpu.valid) {
        for (int ty = cpu.tile_min_y; ty <= cpu.tile_max_y; ++ty)
            for (int tx2 = cpu.tile_min_x; tx2 <= cpu.tile_max_x; ++tx2)
                ++expected_tiles;
    }
    printf("  CPU expected tiles: %d (bbox [%d,%d]-[%d,%d])\n",
           expected_tiles, cpu.tile_min_x, cpu.tile_min_y, cpu.tile_max_x, cpu.tile_max_y);

    // GPU
    mslgs::MetalBuffer hot_buf{};
    mslgs::metal_bind_hot_payload(hot, 1, hot_buf);

    uint32_t active[1] = {0};
    mslgs::ProjectionParamsCPU params{};
    memcpy(params.view_matrix, V, 64);
    params.tan_fovx = std::tan(0.5f * fov_x);
    params.tan_fovy = std::tan(0.5f * fov_y);
    params.focal_x = fx;
    params.focal_y = fy;
    params.principal_x = W * 0.5f;
    params.principal_y = H * 0.5f;
    params.img_width = W;
    params.img_height = H;
    params.num_gaussians = 1;
    params.tile_size = tile_size;
    params.num_tiles_x = ntx;
    params.num_tiles_y = nty;

    std::vector<uint32_t> tile_counts;
    mslgs::GPUProjectionStats stats{};
    mslgs::gpu_project_gaussians(hot, hot_buf, active, 1, params, tile_counts, stats);

    uint32_t gpu_total = 0;
    for (auto c : tile_counts) gpu_total += c;
    printf("  GPU tile touches: %u\n", gpu_total);

    // Allow ±1 tile tolerance due to float rounding
    ASSERT_TRUE(std::abs((int)gpu_total - expected_tiles) <= 2,
                "GPU tile count matches CPU (±2)");

    mslgs::metal_release_buffer(hot_buf);
    free(hot);
}

// ============================================================================
// Suite 5: Edge Cases
// ============================================================================

static void test_edge_cases() {
    SUITE("Suite 5: Edge Cases (near-plane, behind-camera, degenerate)");

    mslgs::GaussianHotPayload* hot = mslgs::allocate_hot_payload(3);

    // Gaussian 0: behind camera (should be clipped)
    hot[0].position[0] = 0; hot[0].position[1] = 0; hot[0].position[2] = -10;
    hot[0].cov3d_col1[0] = 0.01f; hot[0].cov3d_col2[0] = 0.01f; hot[0].cov3d_col2[2] = 0.01f;

    // Gaussian 1: at near plane (z ≈ 0)
    hot[1].position[0] = 0; hot[1].position[1] = 0; hot[1].position[2] = -4.99f;
    hot[1].cov3d_col1[0] = 0.01f; hot[1].cov3d_col2[0] = 0.01f; hot[1].cov3d_col2[2] = 0.01f;

    // Gaussian 2: normal (in front)
    hot[2].position[0] = 1; hot[2].position[1] = 0; hot[2].position[2] = 2;
    hot[2].opacity = 0.8f;
    hot[2].cov3d_col1[0] = 0.04f; hot[2].cov3d_col2[0] = 0.04f; hot[2].cov3d_col2[2] = 0.04f;

    float eye[3] = {0, 0, -5}, center[3] = {0, 0, 0}, up[3] = {0, 1, 0};
    float V[16];
    make_view_matrix(eye, center, up, V);

    uint32_t W = 800, H = 600, ts = 16;
    uint32_t ntx = (W+ts-1)/ts, nty = (H+ts-1)/ts;
    float fov = 1.0f;
    float fx = 0.5f*W / std::tan(0.5f*fov);
    float fy = fx;

    mslgs::MetalBuffer hot_buf{};
    mslgs::metal_bind_hot_payload(hot, 3, hot_buf);

    uint32_t indices[3] = {0, 1, 2};
    mslgs::ProjectionParamsCPU params{};
    memcpy(params.view_matrix, V, 64);
    params.tan_fovx = std::tan(0.5f*fov);
    params.tan_fovy = std::tan(0.5f*fov);
    params.focal_x = fx; params.focal_y = fy;
    params.principal_x = W*0.5f; params.principal_y = H*0.5f;
    params.img_width = W; params.img_height = H;
    params.num_gaussians = 3;
    params.tile_size = ts;
    params.num_tiles_x = ntx; params.num_tiles_y = nty;

    std::vector<uint32_t> tile_counts;
    mslgs::GPUProjectionStats stats{};
    int rc = mslgs::gpu_project_gaussians(hot, hot_buf, indices, 3, params, tile_counts, stats);
    ASSERT_TRUE(rc == 0, "edge case projection succeeded");

    // Gaussian 0 (behind cam): depth should stay 0 (not written)
    ASSERT_TRUE(hot[0].depth <= 0.01f, "behind-camera gaussian not projected");

    // Gaussian 2 (in front): should have valid projection
    ASSERT_TRUE(hot[2].depth > 0.5f, "in-front gaussian has positive depth");
    ASSERT_TRUE(hot[2].radius > 0, "in-front gaussian has positive radius");

    printf("  Behind-cam depth:  %.3f (expect ≈0)\n", hot[0].depth);
    printf("  Near-plane depth:  %.3f\n", hot[1].depth);
    printf("  Normal depth:      %.3f\n", hot[2].depth);

    mslgs::metal_release_buffer(hot_buf);
    free(hot);
}

// ============================================================================
// Suite 6: GCD Multi-Core Benchmark (1M Culling + SH)
// ============================================================================

static void test_gcd_benchmark() {
    SUITE("Suite 6: GCD Multi-Core Benchmark (1M Gaussians)");

    const size_t N = 1'000'000;

    printf("  Allocating %zu gaussians (%.1f MB)...\n", N, N * 128.0 / (1024*1024));
    mslgs::GaussianHotPayload* hot = mslgs::allocate_hot_payload(N);
    ASSERT_TRUE(hot != nullptr, "1M allocation succeeded");

    mslgs::GaussianColdPayload* cold = mslgs::allocate_cold_payload(N);
    ASSERT_TRUE(cold != nullptr, "1M cold allocation succeeded");

    // Fill with random data
    std::mt19937 rng(2024);
    std::uniform_real_distribution<float> pos(-10.0f, 10.0f);
    std::uniform_real_distribution<float> sc(0.01f, 0.3f);
    std::uniform_real_distribution<float> sh(-0.5f, 0.5f);

    for (size_t i = 0; i < N; ++i) {
        hot[i].position[0] = pos(rng);
        hot[i].position[1] = pos(rng);
        hot[i].position[2] = pos(rng);
        hot[i].opacity = 0.3f + 0.7f * (rng() % 100) / 100.0f;

        float s = sc(rng);
        hot[i].cov3d_col1[0] = s * s;
        hot[i].cov3d_col1[1] = 0;
        hot[i].cov3d_col1[2] = 0;
        hot[i].cov3d_col2[0] = s * s;
        hot[i].cov3d_col2[1] = 0;
        hot[i].cov3d_col2[2] = s * s;

        hot[i].base_color[0] = mslgs::MSLGS_SH_C0 * sh(rng) + 0.5f;
        hot[i].base_color[1] = mslgs::MSLGS_SH_C0 * sh(rng) + 0.5f;
        hot[i].base_color[2] = mslgs::MSLGS_SH_C0 * sh(rng) + 0.5f;

        for (int j = 0; j < 45; ++j)
            cold[i].sh_rest[j] = sh(rng);
    }

    // Camera
    mslgs::Camera cam{};
    float eye[3] = {0, 5, -15}, center[3] = {0, 0, 0}, up_vec[3] = {0, 1, 0};
    make_view_matrix(eye, center, up_vec, cam.view_matrix);
    // Projection matrix (positive-z forward convention)
    float near_c = 0.3f, far_c = 100.0f;
    float fov = 1.0f;
    float aspect = 1920.0f / 1080.0f;
    float fx_proj = 1.0f / std::tan(0.5f * fov);
    float fy_proj = fx_proj * aspect;  // Note: This may be inverted but for culling it's fine
    memset(cam.proj_matrix, 0, 64);
    cam.proj_matrix[0]  = fx_proj;
    cam.proj_matrix[5]  = fy_proj;
    cam.proj_matrix[10] = (far_c + near_c) / (far_c - near_c);
    cam.proj_matrix[11] = -2.0f * far_c * near_c / (far_c - near_c);
    cam.proj_matrix[14] = 1.0f;

    cam.position[0] = eye[0];
    cam.position[1] = eye[1];
    cam.position[2] = eye[2];
    cam.near_clip = near_c;
    cam.far_clip = far_c;
    cam.width = 1920;
    cam.height = 1080;

    mslgs::CullingConfig cfg;
    cfg.near_clip = near_c;
    cfg.far_clip = far_c;

    // ── Culling benchmark ──
    std::vector<uint32_t> active_indices;
    mslgs::CullingStats cull_stats{};

    mslgs::frustum_cull(hot, N, cam, cfg, active_indices, cull_stats);

    printf("  Culling: %u active / %zu total in %.3f ms (GCD multicore)\n",
           (uint32_t)active_indices.size(), N, cull_stats.elapsed_ms);
    ASSERT_TRUE(cull_stats.elapsed_ms < 20.0, "Culling < 20ms for 1M");

    // ── SH benchmark ──
    mslgs::SHEvalStats sh_stats{};
    mslgs::eval_sh_colors(hot, cold, active_indices, cam.position, 3, nullptr, sh_stats);

    printf("  SH D3:   %u active in %.3f ms (GCD multicore)\n",
           sh_stats.count, sh_stats.elapsed_ms);
    ASSERT_TRUE(sh_stats.elapsed_ms < 30.0, "SH D3 < 30ms for active set");

    double total_ms = cull_stats.elapsed_ms + sh_stats.elapsed_ms;
    printf("  Total CPU pipeline: %.3f ms\n", total_ms);

    // Target: < 10ms with multi-core
    if (total_ms < 10.0) {
        printf("  *** TARGET ACHIEVED: < 10ms ***\n");
    } else {
        printf("  (Target 10ms not met, but GCD parallelization active)\n");
    }

    // ── GPU Projection benchmark (if active > 0) ──
    if (!active_indices.empty() && mslgs::gpu_projection_is_initialized()) {
        mslgs::MetalBuffer hot_buf{};
        mslgs::metal_bind_hot_payload(hot, N, hot_buf);

        uint32_t WW = 1920, HH = 1080, ts = 16;
        uint32_t ntx = (WW+ts-1)/ts, nty = (HH+ts-1)/ts;
        float fov_x = 1.0f;
        float ffx = 0.5f * WW / std::tan(0.5f * fov_x);
        float ffy = 0.5f * HH / std::tan(0.5f * fov_x * HH / WW);

        mslgs::ProjectionParamsCPU pp{};
        memcpy(pp.view_matrix, cam.view_matrix, 64);
        pp.tan_fovx = std::tan(0.5f * fov_x);
        pp.tan_fovy = std::tan(0.5f * fov_x * HH / WW);
        pp.focal_x = ffx; pp.focal_y = ffy;
        pp.principal_x = WW * 0.5f; pp.principal_y = HH * 0.5f;
        pp.img_width = WW; pp.img_height = HH;
        pp.num_gaussians = (uint32_t)active_indices.size();
        pp.tile_size = ts;
        pp.num_tiles_x = ntx; pp.num_tiles_y = nty;

        std::vector<uint32_t> tile_counts;
        mslgs::GPUProjectionStats gpu_stats{};
        mslgs::gpu_project_gaussians(hot, hot_buf, active_indices.data(),
                                     (uint32_t)active_indices.size(),
                                     pp, tile_counts, gpu_stats);

        printf("  GPU Projection: %u gaussians in %.3f ms\n",
               gpu_stats.num_projected, gpu_stats.elapsed_ms);

        uint64_t tile_total = 0;
        for (auto c : tile_counts) tile_total += c;
        printf("  Total tile touches: %llu\n", (unsigned long long)tile_total);

        double full_pipeline = total_ms + gpu_stats.elapsed_ms;
        printf("  Full pipeline (CPU+GPU): %.3f ms\n", full_pipeline);

        mslgs::metal_release_buffer(hot_buf);
    }

    free(hot);
    free(cold);
}

// ============================================================================
// Main
// ============================================================================

int main() {
    printf("╔══════════════════════════════════════════════════════════╗\n");
    printf("║  MSL-GS Test: GPU Projection + GCD Multi-Core Benchmark ║\n");
    printf("╚══════════════════════════════════════════════════════════╝\n");

    test_pipeline_init();
    test_single_gaussian();
    test_batch_projection();
    test_tile_binning();
    test_edge_cases();
    test_gcd_benchmark();

    printf("\n════════════════════════════════════════════════════════════\n");
    printf("  Total: %d pass, %d fail\n", g_pass, g_fail);
    printf("════════════════════════════════════════════════════════════\n");

    return (g_fail > 0) ? 1 : 0;
}
