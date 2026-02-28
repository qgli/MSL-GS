/**
 * @file test_ply_reader.cpp
 * @brief PLY mmap 摄入器端到端测试
 *
 * 验证策略:
 *   1. 生成合成 PLY（内嵌 C++ 编写器，用于自给自足测试）
 *   2. 解析头部验证
 *   3. 完整摄入并验证 Hot/Cold 数据正确性
 *   4. 协方差数值与理论值对比
 *   5. 128B 对齐验证
 *   6. 错误处理验证（非法文件、截断文件等）
 *
 * 注: 本测试文件自包含合成 PLY 生成逻辑，不依赖 Python脚本。
 *     生成的 PLY 遵循标准 3DGS 62-property binary_little_endian 格式。
 */

#include "mslgs/ply_reader.h"
#include "mslgs/covariance.h"
#include "mslgs/types.h"

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

// ============================================================================
// 测试框架
// ============================================================================

static int g_pass_count = 0;
static int g_fail_count = 0;
static int g_test_count = 0;

#define CHECK(cond, msg) do { \
    g_test_count++; \
    if (!(cond)) { \
        printf("  [FAIL] %s (line %d)\n", msg, __LINE__); \
        g_fail_count++; \
    } else { \
        printf("  [PASS] %s\n", msg); \
        g_pass_count++; \
    } \
} while(0)

#define CHECK_FLOAT_EQ(actual, expected, tol, msg) do { \
    g_test_count++; \
    float _a = (actual), _e = (expected), _t = (tol); \
    if (std::fabs(_a - _e) > _t) { \
        printf("  [FAIL] %s: actual=%.8f, expected=%.8f, diff=%.2e (line %d)\n", \
               msg, _a, _e, std::fabs(_a - _e), __LINE__); \
        g_fail_count++; \
    } else { \
        printf("  [PASS] %s (%.6f ≈ %.6f)\n", msg, _a, _e); \
        g_pass_count++; \
    } \
} while(0)

static constexpr float TOL = 1e-5f;
static constexpr float TOL_LOOSE = 1e-4f;

// ============================================================================
// 内嵌合成 PLY 生成器
// ============================================================================

struct TestGaussian {
    float x, y, z;
    float nx, ny, nz;
    float f_dc[3];
    float f_rest[45];
    float opacity;      // 原始值（log-space）
    float scale[3];     // 原始值（log-space）
    float rot[4];       // 四元数 (w, x, y, z)
};

/**
 * @brief 写入合成 PLY 文件到指定路径
 */
static bool write_synthetic_ply(const std::string& path,
                                const std::vector<TestGaussian>& gaussians) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;

    // 构建头部
    std::string header;
    header += "ply\n";
    header += "format binary_little_endian 1.0\n";
    header += "element vertex " + std::to_string(gaussians.size()) + "\n";

    const char* prop_names[] = {
        "x", "y", "z", "nx", "ny", "nz",
        "f_dc_0", "f_dc_1", "f_dc_2"
    };
    for (int i = 0; i < 9; ++i) {
        header += "property float ";
        header += prop_names[i];
        header += "\n";
    }
    for (int i = 0; i < 45; ++i) {
        header += "property float f_rest_" + std::to_string(i) + "\n";
    }
    header += "property float opacity\n";
    for (int i = 0; i < 3; ++i) {
        header += "property float scale_" + std::to_string(i) + "\n";
    }
    for (int i = 0; i < 4; ++i) {
        header += "property float rot_" + std::to_string(i) + "\n";
    }
    header += "end_header\n";

    fwrite(header.c_str(), 1, header.size(), f);

    // 写入二进制数据
    for (const auto& g : gaussians) {
        // 62 个 float，按顺序写入
        float buf[62];
        int idx = 0;
        buf[idx++] = g.x;  buf[idx++] = g.y;  buf[idx++] = g.z;
        buf[idx++] = g.nx; buf[idx++] = g.ny; buf[idx++] = g.nz;
        buf[idx++] = g.f_dc[0]; buf[idx++] = g.f_dc[1]; buf[idx++] = g.f_dc[2];
        for (int i = 0; i < 45; ++i) buf[idx++] = g.f_rest[i];
        buf[idx++] = g.opacity;
        buf[idx++] = g.scale[0]; buf[idx++] = g.scale[1]; buf[idx++] = g.scale[2];
        buf[idx++] = g.rot[0]; buf[idx++] = g.rot[1];
        buf[idx++] = g.rot[2]; buf[idx++] = g.rot[3];

        fwrite(buf, sizeof(float), 62, f);
    }

    fclose(f);
    return true;
}

/**
 * @brief 创建测试用的高斯数据
 */
static std::vector<TestGaussian> create_test_gaussians() {
    std::vector<TestGaussian> gs;

    // #0: 单位旋转 + 均匀缩放
    {
        TestGaussian g = {};
        g.x = 1.0f; g.y = 2.0f; g.z = 3.0f;
        g.f_dc[0] = 0.5f; g.f_dc[1] = 0.3f; g.f_dc[2] = -0.2f;
        g.opacity = 0.0f;  // sigmoid(0) = 0.5
        g.scale[0] = 0.0f; g.scale[1] = 0.0f; g.scale[2] = 0.0f; // exp(0) = 1
        g.rot[0] = 1.0f; g.rot[1] = 0.0f; g.rot[2] = 0.0f; g.rot[3] = 0.0f;
        gs.push_back(g);
    }

    // #1: 90° X旋转 + 非均匀缩放
    {
        TestGaussian g = {};
        g.x = -1.0f; g.y = 0.5f; g.z = 2.0f;
        g.f_dc[0] = 1.0f; g.f_dc[1] = -0.5f; g.f_dc[2] = 0.8f;
        g.opacity = 2.0f;  // sigmoid(2) ≈ 0.8808
        g.scale[0] = std::log(2.0f);
        g.scale[1] = std::log(0.5f);
        g.scale[2] = std::log(1.0f);
        float c = std::cos(static_cast<float>(M_PI) / 4.0f);
        float s = std::sin(static_cast<float>(M_PI) / 4.0f);
        g.rot[0] = c; g.rot[1] = s; g.rot[2] = 0.0f; g.rot[3] = 0.0f;
        gs.push_back(g);
    }

    // #2: 带 SH 高阶数据
    {
        TestGaussian g = {};
        g.x = 5.0f; g.y = -3.0f; g.z = 0.0f;
        g.f_dc[0] = -1.0f; g.f_dc[1] = 2.0f; g.f_dc[2] = 0.0f;
        g.opacity = -3.0f;  // sigmoid(-3) ≈ 0.0474
        g.scale[0] = std::log(10.0f);
        g.scale[1] = std::log(0.1f);
        g.scale[2] = std::log(1.0f);
        float c = std::cos(static_cast<float>(M_PI) / 8.0f);
        float s = std::sin(static_cast<float>(M_PI) / 8.0f);
        g.rot[0] = c; g.rot[1] = 0.0f; g.rot[2] = s; g.rot[3] = 0.0f;
        // 写入一些 SH rest 数据
        for (int i = 0; i < 45; ++i) {
            g.f_rest[i] = 0.01f * (i + 1);
        }
        gs.push_back(g);
    }

    // #3: 180° Z旋转 + 微小缩放
    {
        TestGaussian g = {};
        g.opacity = 5.0f;
        g.scale[0] = g.scale[1] = g.scale[2] = std::log(0.01f);
        g.rot[0] = 0.0f; g.rot[1] = 0.0f; g.rot[2] = 0.0f; g.rot[3] = 1.0f;
        gs.push_back(g);
    }

    // #4: 任意旋转
    {
        TestGaussian g = {};
        g.x = 10.0f; g.y = -5.0f; g.z = 3.14f;
        g.f_dc[0] = 0.7f; g.f_dc[1] = -0.3f; g.f_dc[2] = 0.1f;
        g.opacity = 1.5f;
        g.scale[0] = -0.5f; g.scale[1] = 0.3f; g.scale[2] = 1.2f;
        g.rot[0] = 0.5f; g.rot[1] = 0.5f; g.rot[2] = 0.5f; g.rot[3] = 0.5f;
        for (int i = 0; i < 45; ++i) {
            g.f_rest[i] = 0.1f * static_cast<float>((i * 7 + 3) % 13 - 6);
        }
        gs.push_back(g);
    }

    return gs;
}

// ============================================================================
// 测试: 头部解析
// ============================================================================

void test_header_parsing(const std::string& ply_path) {
    printf("\n--- Test 1: PLY 头部解析 ---\n");

    mslgs::PlyHeader header;
    int rc = mslgs::parse_ply_header(ply_path, header);

    CHECK(rc == 0, "parse_ply_header 返回 0");
    CHECK(header.vertex_count == 5, "顶点数 == 5");
    CHECK(header.properties_per_vertex == 62, "属性数 == 62");
    CHECK(header.vertex_stride_bytes == 248, "步长 == 248 bytes");
    CHECK(header.is_binary_little_endian, "格式为 binary_little_endian");
    CHECK(header.has_all_3dgs_properties, "完整 3DGS 属性");
    CHECK(header.idx_x == 0, "x 属性索引 == 0");
    CHECK(header.idx_opacity == 54, "opacity 属性索引 == 54");
    CHECK(header.idx_f_dc_0 == 6, "f_dc_0 属性索引 == 6");
    CHECK(header.idx_f_rest_0 == 9, "f_rest_0 属性索引 == 9");
    CHECK(header.idx_scale_0 == 55, "scale_0 属性索引 == 55");
    CHECK(header.idx_rot_0 == 58, "rot_0 属性索引 == 58");
}

// ============================================================================
// 测试: 完整摄入与数据验证
// ============================================================================

void test_full_ingestion(const std::string& ply_path,
                         const std::vector<TestGaussian>& expected) {
    printf("\n--- Test 2: 完整 mmap 摄入 ---\n");

    mslgs::GaussianScene scene;
    int rc = mslgs::ingest_ply(ply_path, scene);

    CHECK(rc == 0, "ingest_ply 返回 0");
    CHECK(scene.count == expected.size(), "图元数量匹配");
    CHECK(scene.hot_payloads != nullptr, "Hot 内存池非空");
    CHECK(scene.cold_payloads != nullptr, "Cold 内存池非空");

    // 128B 对齐验证
    CHECK(mslgs::verify_alignment(scene.hot_payloads, scene.count),
          "所有 Hot 元素 128B 对齐");

    // 打印统计
    mslgs::print_scene_stats(scene);

    // ── 逐元素验证 ──
    for (size_t i = 0; i < expected.size(); ++i) {
        const auto& e = expected[i];
        const auto& hp = scene.hot_payloads[i];
        const auto& cp = scene.cold_payloads[i];
        char msg[128];

        printf("\n  --- 验证 Gaussian #%zu ---\n", i);

        // Position
        snprintf(msg, sizeof(msg), "#%zu position[0]", i);
        CHECK_FLOAT_EQ(hp.position[0], e.x, TOL, msg);
        snprintf(msg, sizeof(msg), "#%zu position[1]", i);
        CHECK_FLOAT_EQ(hp.position[1], e.y, TOL, msg);
        snprintf(msg, sizeof(msg), "#%zu position[2]", i);
        CHECK_FLOAT_EQ(hp.position[2], e.z, TOL, msg);

        // Opacity (activated)
        float expected_opacity = mslgs::sigmoid(e.opacity);
        snprintf(msg, sizeof(msg), "#%zu opacity(sigmoid)", i);
        CHECK_FLOAT_EQ(hp.opacity, expected_opacity, TOL_LOOSE, msg);

        // Covariance
        float cov_expected[6];
        mslgs::quat_scale_to_cov3d(
            e.rot[0], e.rot[1], e.rot[2], e.rot[3],
            e.scale[0], e.scale[1], e.scale[2],
            cov_expected);

        snprintf(msg, sizeof(msg), "#%zu cov3d_col1[0] (Σ00)", i);
        CHECK_FLOAT_EQ(hp.cov3d_col1[0], cov_expected[0], TOL_LOOSE, msg);
        snprintf(msg, sizeof(msg), "#%zu cov3d_col1[1] (Σ01)", i);
        CHECK_FLOAT_EQ(hp.cov3d_col1[1], cov_expected[1], TOL_LOOSE, msg);
        snprintf(msg, sizeof(msg), "#%zu cov3d_col1[2] (Σ02)", i);
        CHECK_FLOAT_EQ(hp.cov3d_col1[2], cov_expected[2], TOL_LOOSE, msg);
        snprintf(msg, sizeof(msg), "#%zu cov3d_col2[0] (Σ11)", i);
        CHECK_FLOAT_EQ(hp.cov3d_col2[0], cov_expected[3], TOL_LOOSE, msg);
        snprintf(msg, sizeof(msg), "#%zu cov3d_col2[1] (Σ12)", i);
        CHECK_FLOAT_EQ(hp.cov3d_col2[1], cov_expected[4], TOL_LOOSE, msg);
        snprintf(msg, sizeof(msg), "#%zu cov3d_col2[2] (Σ22)", i);
        CHECK_FLOAT_EQ(hp.cov3d_col2[2], cov_expected[5], TOL_LOOSE, msg);

        // Base color
        float bc_expected[3];
        mslgs::sh_dc_to_base_color(e.f_dc[0], e.f_dc[1], e.f_dc[2], bc_expected);
        for (int c = 0; c < 3; ++c) {
            snprintf(msg, sizeof(msg), "#%zu base_color[%d]", i, c);
            CHECK_FLOAT_EQ(hp.base_color[c], bc_expected[c], TOL, msg);
        }

        // SH Rest (ColdPayload)
        for (int k = 0; k < 45; ++k) {
            if (std::fabs(e.f_rest[k]) > 1e-8f || std::fabs(cp.sh_rest[k]) > 1e-8f) {
                snprintf(msg, sizeof(msg), "#%zu sh_rest[%d]", i, k);
                CHECK_FLOAT_EQ(cp.sh_rest[k], e.f_rest[k], TOL, msg);
            }
        }

        // GPU 输出字段应为 0
        snprintf(msg, sizeof(msg), "#%zu conic[0]==0", i);
        CHECK_FLOAT_EQ(hp.conic[0], 0.0f, TOL, msg);
        snprintf(msg, sizeof(msg), "#%zu mean2d[0]==0", i);
        CHECK_FLOAT_EQ(hp.mean2d[0], 0.0f, TOL, msg);
        snprintf(msg, sizeof(msg), "#%zu radius==0", i);
        CHECK_FLOAT_EQ(hp.radius, 0.0f, TOL, msg);
        snprintf(msg, sizeof(msg), "#%zu depth==0", i);
        CHECK_FLOAT_EQ(hp.depth, 0.0f, TOL, msg);
    }

    mslgs::free_scene(scene);
    CHECK(scene.hot_payloads == nullptr, "free 后 hot == nullptr");
    CHECK(scene.cold_payloads == nullptr, "free 后 cold == nullptr");
}

// ============================================================================
// 测试: BBox 统计验证
// ============================================================================

void test_bbox_stats(const std::string& ply_path) {
    printf("\n--- Test 3: BBox 统计 ---\n");

    mslgs::GaussianScene scene;
    int rc = mslgs::ingest_ply(ply_path, scene);
    CHECK(rc == 0, "ingest_ply 返回 0");

    // 预期 BBox (从 5 个测试高斯的 position):
    //   #0: (1, 2, 3)     #1: (-1, 0.5, 2)
    //   #2: (5, -3, 0)    #3: (0, 0, 0)
    //   #4: (10, -5, 3.14)
    CHECK_FLOAT_EQ(scene.position_bbox_min[0], -1.0f, TOL, "bbox_min_x == -1");
    CHECK_FLOAT_EQ(scene.position_bbox_min[1], -5.0f, TOL, "bbox_min_y == -5");
    CHECK_FLOAT_EQ(scene.position_bbox_min[2], 0.0f, TOL, "bbox_min_z == 0");

    CHECK_FLOAT_EQ(scene.position_bbox_max[0], 10.0f, TOL, "bbox_max_x == 10");
    CHECK_FLOAT_EQ(scene.position_bbox_max[1], 2.0f, TOL, "bbox_max_y == 2");
    CHECK_FLOAT_EQ(scene.position_bbox_max[2], 3.14f, TOL_LOOSE, "bbox_max_z ≈ 3.14");

    mslgs::free_scene(scene);
}

// ============================================================================
// 测试: 错误处理
// ============================================================================

void test_error_handling() {
    printf("\n--- Test 4: 错误处理 ---\n");

    mslgs::PlyHeader header;
    mslgs::GaussianScene scene;

    // 不存在的文件
    CHECK(mslgs::parse_ply_header("/nonexistent/file.ply", header) == -1,
          "不存在文件 → -1");
    CHECK(mslgs::ingest_ply("/nonexistent/file.ply", scene) == -1,
          "不存在文件 ingest → -1");

    // 非 PLY 文件
    {
        const char* tmp_path = "/tmp/mslgs_test_notply.txt";
        FILE* f = fopen(tmp_path, "w");
        if (f) {
            fprintf(f, "This is not a PLY file\n");
            fclose(f);
            CHECK(mslgs::parse_ply_header(tmp_path, header) == -2,
                  "非 PLY 文件 → -2");
            remove(tmp_path);
        }
    }

    // ASCII 格式 PLY（不支持）
    {
        const char* tmp_path = "/tmp/mslgs_test_ascii.ply";
        FILE* f = fopen(tmp_path, "w");
        if (f) {
            fprintf(f, "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nend_header\n1.0\n");
            fclose(f);
            CHECK(mslgs::parse_ply_header(tmp_path, header) == -3,
                  "ASCII PLY → -3");
            remove(tmp_path);
        }
    }
}

// ============================================================================
// 测试: 大规模摄入（性能与正确性）
// ============================================================================

void test_large_ingestion() {
    printf("\n--- Test 5: 大规模摄入 (10000 高斯) ---\n");

    const size_t N = 10000;
    std::vector<TestGaussian> gs(N);

    // 填充随机数据
    for (size_t i = 0; i < N; ++i) {
        gs[i].x = static_cast<float>(i) * 0.01f;
        gs[i].y = static_cast<float>(i % 100) * 0.1f;
        gs[i].z = static_cast<float>(i % 50) * 0.2f;
        gs[i].f_dc[0] = 0.5f;
        gs[i].f_dc[1] = 0.3f;
        gs[i].f_dc[2] = -0.1f;
        gs[i].opacity = static_cast<float>(i % 10) - 5.0f;
        gs[i].scale[0] = -1.0f;
        gs[i].scale[1] = 0.0f;
        gs[i].scale[2] = 0.5f;
        gs[i].rot[0] = 1.0f;
        gs[i].rot[1] = 0.0f;
        gs[i].rot[2] = 0.0f;
        gs[i].rot[3] = 0.0f;
    }

    std::string ply_path = "/tmp/mslgs_test_large.ply";
    CHECK(write_synthetic_ply(ply_path, gs), "大规模 PLY 写入成功");

    mslgs::GaussianScene scene;
    int rc = mslgs::ingest_ply(ply_path, scene);

    CHECK(rc == 0, "大规模 ingest_ply 返回 0");
    CHECK(scene.count == N, "图元数量 == 10000");
    CHECK(mslgs::verify_alignment(scene.hot_payloads, scene.count),
          "所有 10000 个元素 128B 对齐");

    // 检查内存用量
    size_t hot_mb = N * sizeof(mslgs::GaussianHotPayload);
    size_t cold_mb = N * sizeof(mslgs::GaussianColdPayload);
    printf("  内存: Hot=%.2f MB, Cold=%.2f MB, Total=%.2f MB\n",
           hot_mb / (1024.0 * 1024.0),
           cold_mb / (1024.0 * 1024.0),
           (hot_mb + cold_mb) / (1024.0 * 1024.0));

    // 抽驗最后一个元素
    const auto& hp = scene.hot_payloads[N - 1];
    CHECK_FLOAT_EQ(hp.position[0], gs[N-1].x, TOL, "最后元素 position[0]");

    mslgs::free_scene(scene);
    remove(ply_path.c_str());
}

// ============================================================================
// main
// ============================================================================

int main() {
    printf("===================================================================\n");
    printf("  MSL-GS PLY mmap 摄入器端到端测试\n");
    printf("===================================================================\n");

    // 生成测试 PLY
    auto test_gaussians = create_test_gaussians();
    std::string ply_path = "/tmp/mslgs_test_synthetic.ply";

    printf("\n生成合成 PLY: %s (%zu 个高斯)\n", ply_path.c_str(), test_gaussians.size());
    if (!write_synthetic_ply(ply_path, test_gaussians)) {
        printf("[FATAL] 无法写入测试 PLY 文件!\n");
        return EXIT_FAILURE;
    }

    // 执行测试
    test_header_parsing(ply_path);
    test_full_ingestion(ply_path, test_gaussians);
    test_bbox_stats(ply_path);
    test_error_handling();
    test_large_ingestion();

    // 清理
    remove(ply_path.c_str());

    printf("\n===================================================================\n");
    printf("  结果: %d/%d 通过", g_pass_count, g_test_count);
    if (g_fail_count > 0) {
        printf(", %d 失败", g_fail_count);
    }
    printf("\n===================================================================\n");

    return g_fail_count > 0 ? EXIT_FAILURE : EXIT_SUCCESS;
}
