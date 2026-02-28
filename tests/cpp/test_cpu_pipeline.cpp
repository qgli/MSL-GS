/**
 * @file test_cpu_pipeline.cpp
 * @brief CPU 侧预处理管线端到端测试（视锥剔除 + SH 颜色预计算）
 *
 * 验证点:
 *   1. 视锥剔除正确性: 已知场景中各区域的高斯被正确保留/剔除
 *   2. 不透明度剔除: 低 opacity 高斯被过滤
 *   3. SH 颜色基底函数验证: 已知方向的基底值
 *   4. SH 全阶颜色计算: DC-only vs Degree 3 结果对比
 *   5. CPU 管线整体耗时报告（ms 级）
 *   6. 大规模性能测试: 100K/1M 高斯的剔除 + SH 耗时
 *
 * 所有测试使用合成数据，不依赖外部 PLY 文件。
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <random>

#include "mslgs/types.h"
#include "mslgs/culling.h"
#include "mslgs/sh_eval.h"
#include "mslgs/covariance.h"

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
        printf("  [FAIL] " msg " (%.6f != %.6f, diff=%.8f)\n", ##__VA_ARGS__, _a, _e, std::fabs(_a - _e)); \
        g_fail++; \
    } \
} while(0)

static const float FP32_TOL = 1e-5f;
static const float FP32_TOL_LOOSE = 1e-4f;

// ============================================================================
// 辅助：创建 look-at 相机
// ============================================================================

static void make_look_at_camera(const float eye[3], const float target[3],
                                float fov_deg, int width, int height,
                                mslgs::Camera& cam) {
    // Forward = normalize(target - eye)
    float fx = target[0] - eye[0];
    float fy = target[1] - eye[1];
    float fz = target[2] - eye[2];
    float flen = std::sqrt(fx*fx + fy*fy + fz*fz);
    fx /= flen; fy /= flen; fz /= flen;

    // Right = normalize(forward × up_hint)
    float ux = 0, uy = 1, uz = 0;  // up hint
    float rx = fy*uz - fz*uy;
    float ry = fz*ux - fx*uz;
    float rz = fx*uy - fy*ux;
    float rlen = std::sqrt(rx*rx + ry*ry + rz*rz);
    if (rlen < 1e-6f) {
        ux = 0; uy = 0; uz = 1;
        rx = fy*uz - fz*uy;
        ry = fz*ux - fx*uz;
        rz = fx*uy - fy*ux;
        rlen = std::sqrt(rx*rx + ry*ry + rz*rz);
    }
    rx /= rlen; ry /= rlen; rz /= rlen;

    // Up = right × forward
    ux = ry*fz - rz*fy;
    uy = rz*fx - rx*fz;
    uz = rx*fy - ry*fx;

    // View matrix (world → camera)
    // Camera space: x=right, y=up, z=forward (positive depth)
    float V[16] = {
         rx,  ry,  rz, -(rx*eye[0] + ry*eye[1] + rz*eye[2]),
         ux,  uy,  uz, -(ux*eye[0] + uy*eye[1] + uz*eye[2]),
         fx,  fy,  fz, -(fx*eye[0] + fy*eye[1] + fz*eye[2]),
        0,   0,   0,   1
    };
    memcpy(cam.view_matrix, V, sizeof(V));

    // Perspective projection (positive-z forward convention)
    // Camera-space z is positive for visible points.
    // w_clip = z_cam (positive), z_ndc spans [-1, 1] from near to far.
    float fov = fov_deg * 3.14159265f / 180.0f;
    float aspect = (float)width / (float)height;
    float near = 0.3f;
    float far_ = 1000.0f;
    float f = 1.0f / std::tan(fov / 2.0f);

    float P[16] = {};
    P[0] = f / aspect;
    P[5] = f;
    P[10] = (far_ + near) / (far_ - near);
    P[11] = -2.0f * far_ * near / (far_ - near);
    P[14] = 1.0f;
    memcpy(cam.proj_matrix, P, sizeof(P));

    cam.position[0] = eye[0];
    cam.position[1] = eye[1];
    cam.position[2] = eye[2];
    cam.near_clip = near;
    cam.far_clip = far_;
    cam.width = (uint32_t)width;
    cam.height = (uint32_t)height;
}

// ============================================================================
// Test 1: 基本视锥剔除正确性
// ============================================================================

static void test_basic_frustum_culling() {
    printf("\n--- Test 1: 基本视锥剔除 ---\n");

    // 创建 10 个高斯:
    // 5 个在相机前方 (z > 0 in camera space)
    // 3 个在相机后方
    // 2 个在视锥外但前方
    size_t N = 10;
    auto* hot = mslgs::allocate_hot_payload(N);

    // 相机在原点，朝 -Z 方向看
    float eye[3] = {0, 0, 10};
    float target[3] = {0, 0, 0};
    mslgs::Camera cam;
    make_look_at_camera(eye, target, 60.0f, 1920, 1080, cam);

    // 填充身份协方差 (小球)
    for (size_t i = 0; i < N; ++i) {
        hot[i].cov3d_col1[0] = 1.0f;  // Σ00
        hot[i].cov3d_col1[1] = 0.0f;
        hot[i].cov3d_col1[2] = 0.0f;
        hot[i].cov3d_col2[0] = 1.0f;  // Σ11
        hot[i].cov3d_col2[1] = 0.0f;
        hot[i].cov3d_col2[2] = 1.0f;  // Σ22
        hot[i].opacity = 0.5f;
    }

    // 在正前方 (应该存活)
    hot[0].position[0] = 0; hot[0].position[1] = 0; hot[0].position[2] = 0;
    hot[1].position[0] = 1; hot[1].position[1] = 0; hot[1].position[2] = 2;
    hot[2].position[0] = -1; hot[2].position[1] = 1; hot[2].position[2] = 5;
    hot[3].position[0] = 0; hot[3].position[1] = -1; hot[3].position[2] = 3;
    hot[4].position[0] = 0.5f; hot[4].position[1] = 0.5f; hot[4].position[2] = 1;

    // 在相机后方 (应该被深度剔除)
    hot[5].position[0] = 0; hot[5].position[1] = 0; hot[5].position[2] = 15;
    hot[6].position[0] = 0; hot[6].position[1] = 0; hot[6].position[2] = 20;
    hot[7].position[0] = 1; hot[7].position[1] = 1; hot[7].position[2] = 50;

    // 远在侧面 (应该被视锥剔除)
    hot[8].position[0] = 100; hot[8].position[1] = 0; hot[8].position[2] = 5;
    hot[9].position[0] = 0; hot[9].position[1] = 100; hot[9].position[2] = 5;

    mslgs::CullingConfig config;
    config.enable_opacity = false;  // 先不测不透明度剔除

    std::vector<uint32_t> active;
    mslgs::CullingStats stats;
    mslgs::frustum_cull(hot, N, cam, config, active, stats);

    mslgs::print_culling_stats(stats);

    CHECK(stats.total_count == 10, "总数 == 10");
    CHECK(stats.culled_depth > 0, "有深度剔除 (%u)", stats.culled_depth);
    CHECK(stats.survived_count > 0, "有存活图元 (%u)", stats.survived_count);
    CHECK(stats.survived_count < N, "不是全部存活 (%u < %zu)", stats.survived_count, N);
    CHECK(stats.elapsed_ms >= 0, "耗时非负 (%.3f ms)", stats.elapsed_ms);

    // 前方的 5 个至少有部分存活
    bool found_front = false;
    for (uint32_t idx : active) {
        if (idx <= 4) found_front = true;
    }
    CHECK(found_front, "前方图元至少有一个存活");

    // 后方的不应该存活
    bool found_behind = false;
    for (uint32_t idx : active) {
        if (idx == 5 || idx == 6 || idx == 7) found_behind = true;
    }
    CHECK(!found_behind, "后方图元全部被剔除");

    free(hot);
}

// ============================================================================
// Test 2: 不透明度剔除
// ============================================================================

static void test_opacity_culling() {
    printf("\n--- Test 2: 不透明度剔除 ---\n");

    size_t N = 100;
    auto* hot = mslgs::allocate_hot_payload(N);

    float eye[3] = {0, 0, 10};
    float target[3] = {0, 0, 0};
    mslgs::Camera cam;
    make_look_at_camera(eye, target, 60.0f, 1920, 1080, cam);

    // 所有图元在正前方
    for (size_t i = 0; i < N; ++i) {
        hot[i].position[0] = ((float)(i % 10) - 5.0f) * 0.5f;
        hot[i].position[1] = ((float)(i / 10) - 5.0f) * 0.5f;
        hot[i].position[2] = 0;  // 正前方
        hot[i].cov3d_col1[0] = 0.1f;
        hot[i].cov3d_col2[0] = 0.1f;
        hot[i].cov3d_col2[2] = 0.1f;
        // 50% 低不透明度
        hot[i].opacity = (i % 2 == 0) ? 0.0001f : 0.5f;
    }

    mslgs::CullingConfig config;
    config.enable_opacity = true;
    config.opacity_threshold = 1.0f / 255.0f;

    std::vector<uint32_t> active;
    mslgs::CullingStats stats;
    mslgs::frustum_cull(hot, N, cam, config, active, stats);

    mslgs::print_culling_stats(stats);

    CHECK(stats.culled_opacity == 50, "50 个低不透明度被剔除 (%u)", stats.culled_opacity);
    CHECK(stats.survived_count <= 50, "最多 50 个存活 (%u)", stats.survived_count);

    free(hot);
}

// ============================================================================
// Test 3: 视锥平面提取
// ============================================================================

static void test_frustum_planes() {
    printf("\n--- Test 3: 视锥平面提取 ---\n");

    // 简单正交投影 VP = I (单位矩阵)
    float vp[16] = {};
    vp[0] = 1; vp[5] = 1; vp[10] = 1; vp[15] = 1;

    float planes[6][4];
    mslgs::extract_frustum_planes(vp, planes);

    // 单位 VP 的平面应构成 [-1,1]^3 的立方体
    // 验证法线长度 ≈ 1 (归一化)
    for (int p = 0; p < 6; ++p) {
        float len = std::sqrt(planes[p][0]*planes[p][0] +
                              planes[p][1]*planes[p][1] +
                              planes[p][2]*planes[p][2]);
        CHECK(std::fabs(len - 1.0f) < 0.1f,
              "平面 %d 法线归一化 (|n|=%.4f)", p, len);
    }
}

// ============================================================================
// Test 4: SH 基底函数验证
// ============================================================================

static void test_sh_basis() {
    printf("\n--- Test 4: SH 基底函数验证 ---\n");

    // 方向 (0, 0, 1) — 沿 Z 轴
    float basis_z[16];
    mslgs::eval_sh_basis(0, 0, 1, 3, basis_z);

    // Y0 = SH_C0 = 0.28209479
    CHECK_FLOAT(basis_z[0], 0.28209479f, FP32_TOL, "Y0(0,0,1)");

    // Y1 = -SH_C1 * y = 0 (y=0)
    CHECK_FLOAT(basis_z[1], 0.0f, FP32_TOL, "Y1(0,0,1)");

    // Y2 = SH_C1 * z = SH_C1
    CHECK_FLOAT(basis_z[2], 0.4886025f, FP32_TOL, "Y2(0,0,1)");

    // Y3 = -SH_C1 * x = 0
    CHECK_FLOAT(basis_z[3], 0.0f, FP32_TOL, "Y3(0,0,1)");

    // 方向 (1, 0, 0) — 沿 X 轴
    float basis_x[16];
    mslgs::eval_sh_basis(1, 0, 0, 3, basis_x);

    CHECK_FLOAT(basis_x[0], 0.28209479f, FP32_TOL, "Y0(1,0,0)");
    CHECK_FLOAT(basis_x[1], 0.0f, FP32_TOL, "Y1(1,0,0) = -C1*y = 0");
    CHECK_FLOAT(basis_x[2], 0.0f, FP32_TOL, "Y2(1,0,0) = C1*z = 0");
    CHECK_FLOAT(basis_x[3], -0.4886025f, FP32_TOL, "Y3(1,0,0) = -C1*x");

    // 方向 (0, 1, 0) — 沿 Y 轴
    float basis_y[16];
    mslgs::eval_sh_basis(0, 1, 0, 3, basis_y);

    CHECK_FLOAT(basis_y[0], 0.28209479f, FP32_TOL, "Y0(0,1,0)");
    CHECK_FLOAT(basis_y[1], -0.4886025f, FP32_TOL, "Y1(0,1,0) = -C1*y");
    CHECK_FLOAT(basis_y[2], 0.0f, FP32_TOL, "Y2(0,1,0) = C1*z = 0");
    CHECK_FLOAT(basis_y[3], 0.0f, FP32_TOL, "Y3(0,1,0) = -C1*x = 0");

    // Degree 0 only
    float basis_d0[16];
    mslgs::eval_sh_basis(1, 0, 0, 0, basis_d0);
    CHECK_FLOAT(basis_d0[0], 0.28209479f, FP32_TOL, "Degree 0: Y0");
    CHECK_FLOAT(basis_d0[1], 0.0f, FP32_TOL, "Degree 0: Y1 == 0");
    CHECK_FLOAT(basis_d0[3], 0.0f, FP32_TOL, "Degree 0: Y3 == 0");
}

// ============================================================================
// Test 5: DC-only SH 颜色计算
// ============================================================================

static void test_sh_dc_only() {
    printf("\n--- Test 5: DC-only SH 颜色计算 ---\n");

    size_t N = 3;
    auto* hot = mslgs::allocate_hot_payload(N);
    auto* cold = mslgs::allocate_cold_payload(N);

    // 设置已知的 DC base_color (由 ply_reader 摄入时写入)
    // f_dc = [0.5, 0.0, -0.5] → base_color = SH_C0 * f_dc + 0.5
    float f_dc[9] = {
        0.5f, 0.0f, -0.5f,   // #0
        1.0f, 1.0f,  1.0f,   // #1
       -1.0f, 2.0f,  0.0f    // #2
    };
    for (size_t i = 0; i < N; ++i) {
        hot[i].base_color[0] = mslgs::SH_C0 * f_dc[i*3+0] + 0.5f;
        hot[i].base_color[1] = mslgs::SH_C0 * f_dc[i*3+1] + 0.5f;
        hot[i].base_color[2] = mslgs::SH_C0 * f_dc[i*3+2] + 0.5f;
        hot[i].position[0] = 0;
        hot[i].position[1] = 0;
        hot[i].position[2] = (float)i;
    }

    std::vector<uint32_t> indices = {0, 1, 2};
    float cam_pos[3] = {0, 0, -10};

    mslgs::SHEvalStats sh_stats;
    mslgs::eval_sh_colors(hot, cold, indices, cam_pos, 0, f_dc, sh_stats);

    // DC-only: color = SH_C0 * f_dc + 0.5, clamped [0, 1]
    CHECK_FLOAT(hot[0].base_color[0], std::clamp(0.28209479f * 0.5f + 0.5f, 0.0f, 1.0f),
                FP32_TOL_LOOSE, "#0 R (DC-only)");
    CHECK_FLOAT(hot[0].base_color[1], 0.5f, FP32_TOL_LOOSE, "#0 G (DC-only)");

    // #1: f_dc = (1,1,1) → color = SH_C0 * 1 + 0.5 ≈ 0.782
    CHECK_FLOAT(hot[1].base_color[0], std::clamp(0.28209479f + 0.5f, 0.0f, 1.0f),
                FP32_TOL_LOOSE, "#1 R (DC-only)");

    mslgs::print_sh_eval_stats(sh_stats);

    free(hot);
    free(cold);
}

// ============================================================================
// Test 6: Full Degree-3 SH 颜色计算
// ============================================================================

static void test_sh_degree3() {
    printf("\n--- Test 6: Degree 3 SH 颜色计算 ---\n");

    size_t N = 1;
    auto* hot = mslgs::allocate_hot_payload(N);
    auto* cold = mslgs::allocate_cold_payload(N);

    // 高斯位于 (0, 0, 5)，相机在 (0, 0, -5)
    // 视线方向: normalize((0,0,5) - (0,0,-5)) = (0,0,1)
    hot[0].position[0] = 0; hot[0].position[1] = 0; hot[0].position[2] = 5;
    hot[0].base_color[0] = 0.5f; // 占位

    float f_dc[3] = {1.0f, 0.5f, -0.5f};

    // 设置已知的 SH rest 系数 (全为 0.1 简化验证)
    for (int k = 0; k < 45; ++k) {
        cold[0].sh_rest[k] = 0.1f;
    }

    std::vector<uint32_t> indices = {0};
    float cam_pos[3] = {0, 0, -5};

    // Compute with degree 3
    mslgs::SHEvalStats sh_stats;
    mslgs::eval_sh_colors(hot, cold, indices, cam_pos, 3, f_dc, sh_stats);

    float color_d3[3] = {hot[0].base_color[0], hot[0].base_color[1], hot[0].base_color[2]};

    // 手工计算参考:
    // 方向 (0, 0, 1):
    //   Y0 = SH_C0 ≈ 0.282095
    //   Y1 = -C1*y = 0, Y2 = C1*z = C1, Y3 = -C1*x = 0
    //   Y6 = C2_2 * (2*1 - 0 - 0) = C2_2 * 2 = 0.630783
    //   Y12 = C3_3 * z * (2z² - 3x² - 3y²) = C3_3 * 1 * 2 = 0.746353
    //   其他含 x 或 y 的项 = 0

    // 对 R channel:
    //   = Y0 * 1.0 + Y2 * sh_rest[1*3+0] + Y6 * sh_rest[5*3+0] + Y12 * sh_rest[11*3+0]
    //   + 0.5, 其中非零 basis 的 sh_rest 系数都是 0.1

    // 验证: 颜色在 [0, 1] 范围内
    CHECK(color_d3[0] >= 0.0f && color_d3[0] <= 1.0f, "D3 R in [0,1]: %.6f", color_d3[0]);
    CHECK(color_d3[1] >= 0.0f && color_d3[1] <= 1.0f, "D3 G in [0,1]: %.6f", color_d3[1]);
    CHECK(color_d3[2] >= 0.0f && color_d3[2] <= 1.0f, "D3 B in [0,1]: %.6f", color_d3[2]);

    // DC-only 对比
    auto* hot2 = mslgs::allocate_hot_payload(1);
    hot2[0].position[0] = 0; hot2[0].position[1] = 0; hot2[0].position[2] = 5;

    mslgs::SHEvalStats sh_stats2;
    mslgs::eval_sh_colors(hot2, nullptr, indices, cam_pos, 0, f_dc, sh_stats2);
    float dc_only_r = hot2[0].base_color[0];

    // Degree 3 应该与 DC-only 不同（因为高阶系数非零）
    CHECK(std::fabs(color_d3[0] - dc_only_r) > 0.001f,
          "D3 != DC-only (%.6f vs %.6f)", color_d3[0], dc_only_r);

    printf("  DC-only R = %.6f, Degree 3 R = %.6f\n", dc_only_r, color_d3[0]);

    mslgs::print_sh_eval_stats(sh_stats);

    free(hot);
    free(hot2);
    free(cold);
}

// ============================================================================
// Test 7: 端到端管线 (Culling + SH)
// ============================================================================

static void test_end_to_end_pipeline() {
    printf("\n--- Test 7: 端到端管线 (Culling + SH) ---\n");

    size_t N = 1000;
    auto* hot = mslgs::allocate_hot_payload(N);
    auto* cold = mslgs::allocate_cold_payload(N);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> pos_dist(-5.0f, 5.0f);
    std::uniform_real_distribution<float> sh_dist(-0.5f, 0.5f);
    std::uniform_real_distribution<float> opacity_dist(0.0f, 1.0f);

    // 存储 DC 系数
    std::vector<float> f_dc_all(N * 3);

    for (size_t i = 0; i < N; ++i) {
        hot[i].position[0] = pos_dist(rng);
        hot[i].position[1] = pos_dist(rng);
        hot[i].position[2] = pos_dist(rng);
        hot[i].opacity = opacity_dist(rng);

        // 身份协方差
        hot[i].cov3d_col1[0] = 0.5f;
        hot[i].cov3d_col2[0] = 0.5f;
        hot[i].cov3d_col2[2] = 0.5f;

        // DC 系数
        f_dc_all[i*3+0] = sh_dist(rng);
        f_dc_all[i*3+1] = sh_dist(rng);
        f_dc_all[i*3+2] = sh_dist(rng);

        // 初始 base_color (DC-only)
        hot[i].base_color[0] = mslgs::SH_C0 * f_dc_all[i*3+0] + 0.5f;
        hot[i].base_color[1] = mslgs::SH_C0 * f_dc_all[i*3+1] + 0.5f;
        hot[i].base_color[2] = mslgs::SH_C0 * f_dc_all[i*3+2] + 0.5f;

        // SH rest
        for (int k = 0; k < 45; ++k) {
            cold[i].sh_rest[k] = sh_dist(rng) * 0.1f;
        }
    }

    // 相机
    float eye[3] = {0, 0, 10};
    float target[3] = {0, 0, 0};
    mslgs::Camera cam;
    make_look_at_camera(eye, target, 60.0f, 1920, 1080, cam);

    // Stage 1: Culling
    mslgs::CullingConfig config;
    config.enable_opacity = true;
    config.opacity_threshold = 1.0f / 255.0f;

    std::vector<uint32_t> active;
    mslgs::CullingStats cull_stats;
    mslgs::frustum_cull(hot, N, cam, config, active, cull_stats);

    mslgs::print_culling_stats(cull_stats);

    CHECK(cull_stats.survived_count > 0, "有存活图元");
    CHECK(cull_stats.survived_count < N, "发生了剔除");

    // Stage 2: SH Color Evaluation
    mslgs::SHEvalStats sh_stats;
    mslgs::eval_sh_colors(hot, cold, active, cam.position, 3,
                          f_dc_all.data(), sh_stats);

    mslgs::print_sh_eval_stats(sh_stats);

    // 验证所有 base_color 在 [0, 1]
    bool all_valid = true;
    for (uint32_t idx : active) {
        for (int c = 0; c < 3; ++c) {
            if (hot[idx].base_color[c] < 0.0f || hot[idx].base_color[c] > 1.0f) {
                all_valid = false;
                printf("  [FAIL] 颜色越界 @ %u channel %d: %.6f\n",
                       idx, c, hot[idx].base_color[c]);
                g_fail++;
                break;
            }
        }
        if (!all_valid) break;
    }
    if (all_valid) CHECK(true, "所有 base_color 在 [0,1] 范围内");

    printf("\n  === 管线耗时总结 (1K 高斯) ===\n");
    printf("    剔除:  %.3f ms (存活率 %.1f%%)\n",
           cull_stats.elapsed_ms, cull_stats.survival_rate());
    printf("    SH D3: %.3f ms (%u 个图元)\n",
           sh_stats.elapsed_ms, sh_stats.count);
    printf("    总计:  %.3f ms\n",
           cull_stats.elapsed_ms + sh_stats.elapsed_ms);

    free(hot);
    free(cold);
}

// ============================================================================
// Test 8: 大规模性能基准 (100K / 1M 高斯)
// ============================================================================

static void test_performance_benchmark() {
    printf("\n--- Test 8: 大规模性能基准 ---\n");

    for (size_t N : {100000u, 1000000u}) {
        auto* hot = mslgs::allocate_hot_payload(N);
        auto* cold = mslgs::allocate_cold_payload(N);
        if (!hot || !cold) {
            printf("  [SKIP] 无法分配 %zu 个高斯的内存\n", N);
            free(hot); free(cold);
            continue;
        }

        std::mt19937 rng(42);
        std::uniform_real_distribution<float> pos(-10.0f, 10.0f);
        std::uniform_real_distribution<float> val(-0.5f, 0.5f);

        std::vector<float> f_dc_all(N * 3);

        for (size_t i = 0; i < N; ++i) {
            hot[i].position[0] = pos(rng);
            hot[i].position[1] = pos(rng);
            hot[i].position[2] = pos(rng);
            hot[i].opacity = 0.5f;
            hot[i].cov3d_col1[0] = 1.0f;
            hot[i].cov3d_col2[0] = 1.0f;
            hot[i].cov3d_col2[2] = 1.0f;
            f_dc_all[i*3+0] = val(rng);
            f_dc_all[i*3+1] = val(rng);
            f_dc_all[i*3+2] = val(rng);
            hot[i].base_color[0] = mslgs::SH_C0 * f_dc_all[i*3+0] + 0.5f;
            hot[i].base_color[1] = mslgs::SH_C0 * f_dc_all[i*3+1] + 0.5f;
            hot[i].base_color[2] = mslgs::SH_C0 * f_dc_all[i*3+2] + 0.5f;
            for (int k = 0; k < 45; ++k) cold[i].sh_rest[k] = val(rng) * 0.01f;
        }

        float eye[3] = {0, 0, 30};
        float target[3] = {0, 0, 0};
        mslgs::Camera cam;
        make_look_at_camera(eye, target, 60.0f, 1920, 1080, cam);

        // --- Culling ---
        mslgs::CullingConfig config;
        config.enable_opacity = false;

        std::vector<uint32_t> active;
        mslgs::CullingStats cull_stats;
        mslgs::frustum_cull(hot, N, cam, config, active, cull_stats);

        // --- SH ---
        mslgs::SHEvalStats sh_stats;
        mslgs::eval_sh_colors(hot, cold, active, cam.position, 3,
                              f_dc_all.data(), sh_stats);

        printf("\n  === %zuK 高斯性能报告 ===\n", N / 1000);
        printf("    剔除:   %.3f ms (存活率 %.1f%%, %u 个)\n",
               cull_stats.elapsed_ms, cull_stats.survival_rate(),
               cull_stats.survived_count);
        printf("    SH D3:  %.3f ms (%u 个图元)\n",
               sh_stats.elapsed_ms, sh_stats.count);
        printf("    总计:   %.3f ms\n",
               cull_stats.elapsed_ms + sh_stats.elapsed_ms);
        if (sh_stats.count > 0 && sh_stats.elapsed_ms > 0) {
            printf("    SH 吞吐: %.1f M gaussians/s\n",
                   sh_stats.count / sh_stats.elapsed_ms / 1000.0);
        }
        printf("    内存:   Hot=%.1f MB, Cold=%.1f MB\n",
               N * sizeof(mslgs::GaussianHotPayload) / (1024.0 * 1024.0),
               N * sizeof(mslgs::GaussianColdPayload) / (1024.0 * 1024.0));

        CHECK(cull_stats.elapsed_ms < 500.0, "%zuK 剔除 < 500ms (%.3f ms)",
              N/1000, cull_stats.elapsed_ms);
        CHECK(sh_stats.elapsed_ms < 500.0, "%zuK SH < 500ms (%.3f ms)",
              N/1000, sh_stats.elapsed_ms);

        free(hot);
        free(cold);
    }
}

// ============================================================================
// Main
// ============================================================================

int main() {
    printf("===================================================================\n");
    printf("  MSL-GS CPU 预处理管线测试 (Culling + SH)\n");
    printf("===================================================================\n");

    test_basic_frustum_culling();
    test_opacity_culling();
    test_frustum_planes();
    test_sh_basis();
    test_sh_dc_only();
    test_sh_degree3();
    test_end_to_end_pipeline();
    test_performance_benchmark();

    printf("\n===================================================================\n");
    printf("  结果: %d/%d 通过\n", g_pass, g_pass + g_fail);
    printf("===================================================================\n");

    return g_fail > 0 ? 1 : 0;
}
