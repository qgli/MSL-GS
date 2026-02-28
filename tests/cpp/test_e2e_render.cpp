/**
 * @file test_e2e_render.cpp
 * @brief E2E 渲染测试 — 同步光栅化首屏验证
 *
 * 测试策略:
 *   1. 构造 5 个不同颜色、位置、深度的高斯
 *   2. 跳过 SH 预计算 (skip_sh), 直接手动设置 base_color
 *   3. 执行完整管线: init → bind → project → sort → rasterize → readback
 *   4. 保存 PPM 图像文件, 进行视觉验证
 *   5. 基本像素断言: 中心区域不为纯背景色
 *
 * 场景布局 (512×512, 60° FOV, 相机在原点看向 +Z):
 *
 *   黄色    (0.0,  0.0,  2.0)  scale=0.08  — 画面中心, 最近, 最大
 *   红色    (-0.4, -0.1, 3.0)  scale=0.06  — 画面偏左上
 *   绿色    (0.3,  0.15, 4.0)  scale=0.06  — 画面偏右下
 *   蓝色    (0.0, -0.35, 5.0)  scale=0.05  — 画面上方
 *   品红    (0.15, 0.4,  6.0)  scale=0.05  — 画面偏下右
 *
 * 测试套件:
 *   Suite 1: 管线初始化 (Metal + Projection + Sorter + Renderer)
 *   Suite 2: 场景构建与 Metal Buffer 绑定
 *   Suite 3: GPU 投影
 *   Suite 4: GPU 排序
 *   Suite 5: GPU 光栅化 + 像素回读
 *   Suite 6: 视觉断言 + PPM 输出
 */

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <string>

#include "mslgs/types.h"
#include "mslgs/metal_context.h"
#include "mslgs/gpu_projection.h"
#include "mslgs/gpu_sorter.h"
#include "mslgs/renderer.h"
#include "mslgs/culling.h"

// PPM 写入器
#include "../../tools/image_writer.h"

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

#define SUITE(name) printf("\n=== %s ===\n", name)

// ============================================================================
// Shader 路径
// ============================================================================

#ifndef MSLGS_SHADER_DIR
#error "MSLGS_SHADER_DIR must be defined"
#endif

static const std::string SHADER_DIR = MSLGS_SHADER_DIR;
static const std::string PROJECTION_SHADER = SHADER_DIR + "/projection.metal";
static const std::string BINNING_SHADER    = SHADER_DIR + "/binning.metal";
static const std::string SORT_SHADER       = SHADER_DIR + "/bitonic_sort.metal";
static const std::string RASTERIZE_SHADER  = SHADER_DIR + "/rasterize.metal";

// ============================================================================
// 渲染参数
// ============================================================================

static const uint32_t IMG_W = 512;
static const uint32_t IMG_H = 512;
static const uint32_t TILE_SIZE = 16;
static const uint32_t NUM_GAUSSIANS = 5;

// ============================================================================
// 辅助函数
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
    float fov_deg = 60.0f)
{
    mslgs::ProjectionParamsCPU p{};
    make_view_matrix(p.view_matrix, 0, 0, 0);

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

    // 简单透视投影矩阵 (row-major)
    memset(p.proj_matrix, 0, 16 * sizeof(float));
    p.proj_matrix[0]  = p.focal_x * 2.0f / (float)img_w;
    p.proj_matrix[5]  = p.focal_y * 2.0f / (float)img_h;
    p.proj_matrix[10] = 1.0f;
    p.proj_matrix[14] = 1.0f;
    p.proj_matrix[15] = 0.0f;

    return p;
}

static void setup_gaussian(
    mslgs::GaussianHotPayload& g,
    float x, float y, float z,
    float scale,
    float r, float green, float b,
    float opacity = 0.9f)
{
    memset(&g, 0, sizeof(g));
    g.position[0] = x;
    g.position[1] = y;
    g.position[2] = z;
    g.opacity = opacity;

    // 各向同性协方差
    float s2 = scale * scale;
    g.cov3d_col1[0] = s2;   // Σ11
    g.cov3d_col1[1] = 0.0f;
    g.cov3d_col1[2] = 0.0f;
    g.cov3d_col2[0] = s2;   // Σ22
    g.cov3d_col2[1] = 0.0f;
    g.cov3d_col2[2] = s2;   // Σ33

    // 直接设置 base_color (skip SH)
    g.base_color[0] = r;
    g.base_color[1] = green;
    g.base_color[2] = b;
}

// ============================================================================
// main
// ============================================================================

int main() {
    printf("╔══════════════════════════════════════════════════════════╗\n");
    printf("║  MSL-GS Step 6.1 — E2E 同步光栅化首屏测试              ║\n");
    printf("╚══════════════════════════════════════════════════════════╝\n");

    // ════════════════════════════════════════════════════════════════════
    // Suite 1: 管线初始化
    // ════════════════════════════════════════════════════════════════════

    SUITE("Suite 1: 管线初始化");

    auto metal_info = mslgs::metal_init();
    ASSERT_TRUE(metal_info.success, "Metal 初始化");
    printf("  设备: %s\n", metal_info.device_name.c_str());

    int ret = mslgs::gpu_projection_init(PROJECTION_SHADER.c_str());
    ASSERT_TRUE(ret == 0, "投影 shader 编译");
    printf("  投影 shader 初始化: %s\n", ret == 0 ? "OK" : "FAIL");

    ret = mslgs::gpu_sorter_init(BINNING_SHADER.c_str(), SORT_SHADER.c_str());
    ASSERT_TRUE(ret == 0, "排序 shader 编译");
    printf("  排序 shader 初始化: %s\n", ret == 0 ? "OK" : "FAIL");

    ret = mslgs::renderer_init(RASTERIZE_SHADER.c_str());
    ASSERT_TRUE(ret == 0, "光栅化 shader 编译");
    printf("  光栅化 shader 初始化: %s\n", ret == 0 ? "OK" : "FAIL");

    if (ret != 0) {
        printf("  光栅化初始化失败, 无法继续测试\n");
        printf("\n总计: PASS=%d  FAIL=%d\n", g_pass, g_fail);
        return g_fail > 0 ? 1 : 0;
    }

    // ════════════════════════════════════════════════════════════════════
    // Suite 2: 场景构建与 Metal Buffer 绑定
    // ════════════════════════════════════════════════════════════════════

    SUITE("Suite 2: 场景构建");

    // 分配对齐的 HotPayload (128B 对齐)
    mslgs::GaussianHotPayload* hot =
        (mslgs::GaussianHotPayload*)aligned_alloc(
            128, NUM_GAUSSIANS * sizeof(mslgs::GaussianHotPayload));
    ASSERT_TRUE(hot != nullptr, "HotPayload 分配");
    memset(hot, 0, NUM_GAUSSIANS * sizeof(mslgs::GaussianHotPayload));

    // 构造 5 个彩色高斯
    //              位置(x,y,z)    scale   颜色(R,G,B)       opacity
    setup_gaussian(hot[0],  0.0f,  0.0f,  2.0f, 0.08f,  1.0f, 1.0f, 0.0f, 0.85f);  // 黄色 (中心, 最近)
    setup_gaussian(hot[1], -0.4f, -0.1f,  3.0f, 0.06f,  1.0f, 0.2f, 0.1f, 0.90f);  // 红色 (左上)
    setup_gaussian(hot[2],  0.3f,  0.15f, 4.0f, 0.06f,  0.1f, 0.9f, 0.2f, 0.90f);  // 绿色 (右下)
    setup_gaussian(hot[3],  0.0f, -0.35f, 5.0f, 0.05f,  0.1f, 0.2f, 1.0f, 0.85f);  // 蓝色 (上方)
    setup_gaussian(hot[4],  0.15f, 0.4f,  6.0f, 0.05f,  0.9f, 0.1f, 0.9f, 0.85f);  // 品红 (下右)

    printf("  已创建 %u 个彩色高斯\n", NUM_GAUSSIANS);

    // 绑定 Metal Buffer
    mslgs::MetalBuffer hot_buffer{};
    ret = mslgs::metal_bind_hot_payload(hot, NUM_GAUSSIANS, hot_buffer);
    ASSERT_TRUE(ret == 0, "Metal Buffer 绑定");
    printf("  Metal Buffer: %s (%.1f KB)\n",
           hot_buffer.is_no_copy ? "零拷贝" : "拷贝模式",
           hot_buffer.length / 1024.0);

    // 所有高斯都活跃 (无剔除)
    std::vector<uint32_t> active_indices(NUM_GAUSSIANS);
    for (uint32_t i = 0; i < NUM_GAUSSIANS; ++i)
        active_indices[i] = i;

    // ════════════════════════════════════════════════════════════════════
    // Suite 3: GPU 投影
    // ════════════════════════════════════════════════════════════════════

    SUITE("Suite 3: GPU 投影");

    auto params = make_params(IMG_W, IMG_H);
    params.num_gaussians = NUM_GAUSSIANS;

    mslgs::GPUProjectionStats proj_stats{};
    std::vector<uint32_t> tile_counts;

    ret = mslgs::gpu_project_gaussians(
        hot, hot_buffer,
        active_indices.data(), (uint32_t)active_indices.size(),
        params, tile_counts, proj_stats);

    ASSERT_TRUE(ret == 0, "GPU 投影成功");
    ASSERT_TRUE(proj_stats.success, "投影统计成功");
    printf("  投影耗时: %.2f ms\n", proj_stats.elapsed_ms);
    printf("  Tile 计数: %zu 个 tile\n", tile_counts.size());

    // 验证: 中心高斯 (黄色) 应投影到画面中心
    printf("  黄色高斯 mean2d: (%.1f, %.1f), radius: %.1f, depth: %.1f\n",
           hot[0].mean2d[0], hot[0].mean2d[1], hot[0].radius, hot[0].depth);
    ASSERT_TRUE(hot[0].depth > 0.0f, "黄色高斯深度 > 0");

    // ════════════════════════════════════════════════════════════════════
    // Suite 4: GPU 排序
    // ════════════════════════════════════════════════════════════════════

    SUITE("Suite 4: GPU 排序");

    std::vector<uint32_t> tile_offsets;
    mslgs::MetalBuffer kv_buffer{};
    mslgs::GPUSorterStats sort_stats{};

    ret = mslgs::gpu_sort_tiles(
        hot, hot_buffer,
        active_indices.data(), (uint32_t)active_indices.size(),
        params, tile_counts,
        tile_offsets, kv_buffer, sort_stats);

    ASSERT_TRUE(ret == 0, "GPU 排序成功");
    ASSERT_TRUE(sort_stats.success, "排序统计成功");
    printf("  总交叉数: %u\n", sort_stats.total_intersections);
    printf("  前缀和: %.2f ms, 分发: %.2f ms, 排序: %.2f ms\n",
           sort_stats.prefix_sum_ms, sort_stats.binning_ms, sort_stats.sort_ms);

    // ════════════════════════════════════════════════════════════════════
    // Suite 5: GPU 光栅化 + 像素回读
    // ════════════════════════════════════════════════════════════════════

    SUITE("Suite 5: GPU 光栅化 + 像素回读");

    // 同步 base_color (skip_sh 模式下不严格需要, 但验证接口可用性)
    mslgs::renderer_sync_base_color(
        hot, hot_buffer,
        active_indices.data(), (uint32_t)active_indices.size());

    mslgs::RendererConfig render_config;
    render_config.width  = IMG_W;
    render_config.height = IMG_H;
    render_config.bg_r   = 0.05f;    // 深灰背景
    render_config.bg_g   = 0.05f;
    render_config.bg_b   = 0.08f;
    render_config.tile_size = TILE_SIZE;

    mslgs::RendererStats render_stats{};

    ret = mslgs::renderer_render_frame(
        hot_buffer, tile_offsets, tile_counts,
        kv_buffer, render_config, render_stats);

    ASSERT_TRUE(ret == 0, "光栅化成功");
    ASSERT_TRUE(render_stats.success, "光栅化统计成功");
    printf("  光栅化耗时: %.2f ms\n", render_stats.rasterize_ms);

    if (!render_stats.success) {
        printf("  错误: %s\n", render_stats.error_message.c_str());
    }

    // 像素回读
    std::vector<uint8_t> pixels;
    ret = mslgs::renderer_read_pixels(IMG_W, IMG_H, pixels);
    ASSERT_TRUE(ret == 0, "像素回读成功");
    ASSERT_EQ((uint32_t)pixels.size(), IMG_W * IMG_H * 4, "像素数据大小");

    // ════════════════════════════════════════════════════════════════════
    // Suite 6: 视觉断言 + PPM 输出
    // ════════════════════════════════════════════════════════════════════

    SUITE("Suite 6: 视觉断言 + PPM 输出");

    // 统计非背景像素数
    uint32_t non_bg_count = 0;
    uint8_t bg_r = (uint8_t)(render_config.bg_r * 255.0f);
    uint8_t bg_g = (uint8_t)(render_config.bg_g * 255.0f);
    uint8_t bg_b = (uint8_t)(render_config.bg_b * 255.0f);

    for (uint32_t i = 0; i < IMG_W * IMG_H; ++i) {
        uint8_t r = pixels[i * 4 + 0];
        uint8_t g = pixels[i * 4 + 1];
        uint8_t b = pixels[i * 4 + 2];
        // 允许 ±2 的容差
        if (abs((int)r - (int)bg_r) > 2 ||
            abs((int)g - (int)bg_g) > 2 ||
            abs((int)b - (int)bg_b) > 2) {
            ++non_bg_count;
        }
    }

    printf("  非背景像素: %u / %u (%.1f%%)\n",
           non_bg_count, IMG_W * IMG_H,
           100.0f * non_bg_count / (IMG_W * IMG_H));

    ASSERT_TRUE(non_bg_count > 100, "渲染输出包含高斯 (>100 非背景像素)");

    // 检查中心像素 (256, 256) — 应该被黄色高斯覆盖
    uint32_t center_idx = (256 * IMG_W + 256) * 4;
    uint8_t cx_r = pixels[center_idx + 0];
    uint8_t cx_g = pixels[center_idx + 1];
    uint8_t cx_b = pixels[center_idx + 2];

    printf("  中心像素 (256,256): R=%u G=%u B=%u\n", cx_r, cx_g, cx_b);

    // 黄色高斯在中心: R 和 G 通道应远大于背景
    ASSERT_TRUE(cx_r > bg_r + 20, "中心像素 R 通道 > 背景 + 20");
    ASSERT_TRUE(cx_g > bg_g + 20, "中心像素 G 通道 > 背景 + 20");

    // 检查红色高斯区域 (约 px 197, py 241)
    // 红色高斯 (-0.4, -0.1, 3) 投影: mean2d ≈ (256-59, 256-15) ≈ (197, 241)
    uint32_t red_idx = (241 * IMG_W + 197) * 4;
    uint8_t rx_r = pixels[red_idx + 0];
    printf("  红色区 (197,241): R=%u G=%u B=%u\n",
           rx_r, pixels[red_idx + 1], pixels[red_idx + 2]);

    // 保存 PPM 输出
    std::string ppm_path = SHADER_DIR;
    ppm_path = ppm_path.substr(0, ppm_path.rfind('/'));  // 上升到项目根目录
    ppm_path += "/output/e2e_render.ppm";

    // 确保 output 目录存在
    std::string mkdir_cmd = "mkdir -p " + ppm_path.substr(0, ppm_path.rfind('/'));
    system(mkdir_cmd.c_str());

    bool ppm_ok = mslgs::write_ppm(ppm_path.c_str(), pixels.data(), IMG_W, IMG_H);
    ASSERT_TRUE(ppm_ok, "PPM 文件写入成功");
    printf("  PPM 输出: %s\n", ppm_path.c_str());

    // 额外: 打印每个高斯的投影信息
    printf("\n  ── 高斯投影详情 ──\n");
    const char* names[] = {"黄色", "红色", "绿色", "蓝色", "品红"};
    for (uint32_t i = 0; i < NUM_GAUSSIANS; ++i) {
        printf("  %s: mean2d=(%.1f, %.1f) radius=%.1f depth=%.2f\n",
               names[i],
               hot[i].mean2d[0], hot[i].mean2d[1],
               hot[i].radius, hot[i].depth);
    }

    // ════════════════════════════════════════════════════════════════════
    // 清理
    // ════════════════════════════════════════════════════════════════════

    mslgs::renderer_shutdown();
    mslgs::gpu_sorter_shutdown();
    mslgs::gpu_projection_shutdown();
    mslgs::metal_release_buffer(kv_buffer);
    mslgs::metal_release_buffer(hot_buffer);
    free(hot);

    // ════════════════════════════════════════════════════════════════════
    // 总结
    // ════════════════════════════════════════════════════════════════════

    printf("\n══════════════════════════════════════════════════════════\n");
    printf("  E2E 渲染测试结果: PASS=%d  FAIL=%d\n", g_pass, g_fail);
    printf("══════════════════════════════════════════════════════════\n");

    return g_fail > 0 ? 1 : 0;
}
