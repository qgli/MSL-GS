/**
 * @file main.mm
 * @brief MSL-GS 实时交互视窗 — 纯血 AppKit + MetalKit
 *
 * Step 7.1: 零第三方依赖的 macOS 百万高斯实时漫游窗口。
 *
 * 架构:
 *   NSApplication → NSWindow → MTKView (MTKViewDelegate)
 *   每帧回调 drawInMTKView:
 *     1. 处理键盘/鼠标输入 → CameraController 更新
 *     2. CPU: frustum_cull → eval_sh_colors
 *     3. GPU sync: gpu_project
 *     4. CPU: prefix_sum
 *     5. GPU async: renderer_async_submit (bin+sort+raster)
 *     6. Wait slot → Blit slot_texture → MTKView drawable
 *
 * 用法:
 *   ./mslgs_viewer [path/to/model.ply]
 *   若无参数, 自动生成 1M 随机彩色高斯球。
 */

#import <Cocoa/Cocoa.h>
#import <Metal/Metal.h>
#import <MetalKit/MetalKit.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <chrono>
#include <string>

#include "mslgs/types.h"
#include "mslgs/ply_reader.h"
#include "mslgs/metal_context.h"
#include "mslgs/culling.h"
#include "mslgs/sh_eval.h"
#include "mslgs/gpu_projection.h"
#include "mslgs/gpu_sorter.h"
#include "mslgs/renderer.h"
#include "mslgs/camera_controller.h"

// ============================================================================
// 全局引擎状态
// ============================================================================

static const uint32_t RENDER_W = 1280;
static const uint32_t RENDER_H = 720;

struct EngineState {
    // 场景
    mslgs::GaussianScene   scene = {};
    bool                   owns_scene = false;  // true if generated (need free)
    mslgs::MetalBuffer     hot_buffer = {};
    uint32_t               frame_index = 0;

    // 管线全局
    mslgs::CameraController  camera;
    std::string              shader_dir;

    // Per-frame
    std::vector<uint32_t>  active_indices;
    mslgs::CullingStats    cull_stats = {};
    mslgs::SHEvalStats     sh_stats = {};
    mslgs::GPUProjectionStats proj_stats = {};
    std::vector<uint32_t>  tile_counts;
    std::vector<uint32_t>  tile_offsets;
    mslgs::MetalBuffer     kv_buffer = {};  // single KV buffer

    // Blit pipeline
    id<MTLRenderPipelineState> blit_pipeline = nil;

    // 性能
    double last_frame_ms = 0.0;
    uint64_t total_frames = 0;
    double fps_accum_ms = 0.0;
    uint32_t fps_frame_count = 0;
    double display_fps = 0.0;

    // 输入
    bool keys[256] = {};
};

static EngineState g_engine;

// ============================================================================
// 场景生成 (随机 1M 高斯)
// ============================================================================

static void generate_random_scene(uint32_t count) {
    printf("[viewer] 生成 %u 个随机高斯...\n", count);
    auto& e = g_engine;
    e.scene.count = count;
    e.scene.hot_payloads = mslgs::allocate_hot_payload(count);
    e.scene.cold_payloads = mslgs::allocate_cold_payload(count);
    e.owns_scene = true;

    srand(42);
    for (uint32_t i = 0; i < count; ++i) {
        auto& h = e.scene.hot_payloads[i];
        // 位置: 均匀分布于 [-3, 3]^3
        h.position[0] = ((float)rand() / RAND_MAX) * 6.0f - 3.0f;
        h.position[1] = ((float)rand() / RAND_MAX) * 6.0f - 3.0f;
        h.position[2] = ((float)rand() / RAND_MAX) * 6.0f - 3.0f;
        // 不透明度
        h.opacity = 0.5f + 0.5f * ((float)rand() / RAND_MAX);
        // 协方差 (isotropic)
        float s = 0.005f + 0.03f * ((float)rand() / RAND_MAX);
        float s2 = s * s;
        h.cov3d_col1[0] = s2;  h.cov3d_col1[1] = 0; h.cov3d_col1[2] = 0;
        h.cov3d_col2[0] = s2;  h.cov3d_col2[1] = 0; h.cov3d_col2[2] = s2;
        // 颜色 (DC only)
        h.base_color[0] = (float)rand() / RAND_MAX;
        h.base_color[1] = (float)rand() / RAND_MAX;
        h.base_color[2] = (float)rand() / RAND_MAX;
    }
    printf("[viewer] 场景生成完成\n");
}

// ============================================================================
// 管线初始化
// ============================================================================

static bool init_pipeline(const char* ply_path) {
    auto& e = g_engine;

    // Metal
    auto info = mslgs::metal_init();
    if (!info.success) {
        fprintf(stderr, "[viewer] Metal 初始化失败: %s\n", info.error_message.c_str());
        return false;
    }
    printf("[viewer] Metal: %s\n", info.device_name.c_str());

    // 场景加载
    if (ply_path && strlen(ply_path) > 0) {
        int rc = mslgs::ingest_ply(ply_path, e.scene);
        if (rc < 0) {
            fprintf(stderr, "[viewer] PLY 加载失败 (rc=%d): %s\n", rc, ply_path);
            generate_random_scene(1000000);
        } else {
            printf("[viewer] PLY 加载: %zu 高斯 from %s\n", e.scene.count, ply_path);
            e.owns_scene = true;
        }
    } else {
        generate_random_scene(1000000);
    }

    // Hot Buffer (单缓冲 — viewer 中渲染是顺序的)
    {
        int rc = mslgs::metal_bind_hot_payload(
            e.scene.hot_payloads, e.scene.count, e.hot_buffer);
        if (rc < 0) {
            fprintf(stderr, "[viewer] Hot buffer bind 失败\n");
            return false;
        }
        printf("[viewer] Hot buffer: %s, %zu bytes\n",
               e.hot_buffer.is_no_copy ? "zero-copy" : "copy", e.hot_buffer.length);
    }

    // GPU 管线
    std::string proj_path  = e.shader_dir + "/projection.metal";
    std::string bin_path   = e.shader_dir + "/binning.metal";
    std::string sort_path  = e.shader_dir + "/bitonic_sort.metal";

    if (mslgs::gpu_projection_init(proj_path.c_str()) < 0) {
        fprintf(stderr, "[viewer] 投影管线初始化失败\n");
        return false;
    }
    if (mslgs::gpu_sorter_init(bin_path.c_str(), sort_path.c_str()) < 0) {
        fprintf(stderr, "[viewer] 排序管线初始化失败\n");
        return false;
    }
    if (mslgs::renderer_async_init(e.shader_dir.c_str()) < 0) {
        fprintf(stderr, "[viewer] 异步渲染器初始化失败\n");
        return false;
    }

    // 相机初始化: 从场景 bbox 推导
    {
        float cx = (e.scene.position_bbox_min[0] + e.scene.position_bbox_max[0]) * 0.5f;
        float cy = (e.scene.position_bbox_min[1] + e.scene.position_bbox_max[1]) * 0.5f;
        float cz = (e.scene.position_bbox_min[2] + e.scene.position_bbox_max[2]) * 0.5f;
        float dx = e.scene.position_bbox_max[0] - e.scene.position_bbox_min[0];
        float dy = e.scene.position_bbox_max[1] - e.scene.position_bbox_min[1];
        float dz = e.scene.position_bbox_max[2] - e.scene.position_bbox_min[2];
        float diag = std::sqrt(dx*dx + dy*dy + dz*dz);
        if (diag < 0.001f) diag = 10.0f;  // fallback

        e.camera.target   = {cx, cy, cz};
        e.camera.distance  = diag * 0.8f;
        e.camera.yaw       = 0.0f;
        e.camera.pitch     = 0.3f;
        e.camera.viewport_w = RENDER_W;
        e.camera.viewport_h = RENDER_H;
        e.camera.near_clip  = diag * 0.001f;
        e.camera.far_clip   = diag * 10.0f;

        printf("[viewer] Scene bbox: (%.2f,%.2f,%.2f) → (%.2f,%.2f,%.2f)  diag=%.2f\n",
               e.scene.position_bbox_min[0], e.scene.position_bbox_min[1],
               e.scene.position_bbox_min[2], e.scene.position_bbox_max[0],
               e.scene.position_bbox_max[1], e.scene.position_bbox_max[2], diag);
        auto eye = e.camera.get_eye();
        printf("[viewer] Camera: target=(%.2f,%.2f,%.2f) eye=(%.2f,%.2f,%.2f) dist=%.2f\n",
               cx, cy, cz, eye.x, eye.y, eye.z, e.camera.distance);
    }

    printf("[viewer] 管线初始化完成 (%zu 高斯)\n", e.scene.count);
    return true;
}

// ============================================================================
// Blit Pipeline 创建
// ============================================================================

static id<MTLRenderPipelineState> create_blit_pipeline(id<MTLDevice> device,
                                                        MTLPixelFormat fmt) {
    NSError* err = nil;
    std::string blit_path = g_engine.shader_dir + "/blit.metal";
    NSString* src = [NSString stringWithContentsOfFile:
        [NSString stringWithUTF8String:blit_path.c_str()]
        encoding:NSUTF8StringEncoding error:&err];
    if (!src) {
        fprintf(stderr, "[viewer] 无法读取 blit.metal: %s\n",
                [[err localizedDescription] UTF8String]);
        return nil;
    }

    id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
    if (!lib) {
        fprintf(stderr, "[viewer] blit.metal 编译失败: %s\n",
                [[err localizedDescription] UTF8String]);
        return nil;
    }

    id<MTLFunction> vert = [lib newFunctionWithName:@"blit_vertex"];
    id<MTLFunction> frag = [lib newFunctionWithName:@"blit_fragment"];
    if (!vert || !frag) {
        fprintf(stderr, "[viewer] blit shader 函数未找到\n");
        return nil;
    }

    MTLRenderPipelineDescriptor* desc = [[MTLRenderPipelineDescriptor alloc] init];
    desc.vertexFunction   = vert;
    desc.fragmentFunction = frag;
    desc.colorAttachments[0].pixelFormat = fmt;

    id<MTLRenderPipelineState> pso = [device newRenderPipelineStateWithDescriptor:desc error:&err];
    if (!pso) {
        fprintf(stderr, "[viewer] blit PSO 创建失败: %s\n",
                [[err localizedDescription] UTF8String]);
    }
    return pso;
}

// ============================================================================
// 渲染一帧 (返回 true 如果成功 blit 了内容到 drawable)
// ============================================================================

static bool render_frame(id<MTLTexture> drawable_texture,
                         id<MTLCommandBuffer> cmd_buf) {
    auto& e = g_engine;
    auto t0 = std::chrono::high_resolution_clock::now();

    uint32_t slot = e.frame_index % 2;

    // 1. Wait for previous GPU work on this slot
    mslgs::renderer_async_wait_slot(slot);

    // Release old KV buffer
    if (e.kv_buffer.handle) {
        mslgs::metal_release_buffer(e.kv_buffer);
        e.kv_buffer = {};
    }

    // 2. Camera
    e.camera.on_key_move(
        e.keys['w'] || e.keys['W'], e.keys['s'] || e.keys['S'],
        e.keys['a'] || e.keys['A'], e.keys['d'] || e.keys['D'],
        e.keys['q'] || e.keys['Q'], e.keys['e'] || e.keys['E']);

    mslgs::Camera cam = {};
    e.camera.fill_camera(cam.view_matrix, cam.proj_matrix, cam.position);
    cam.near_clip = e.camera.near_clip;
    cam.far_clip  = e.camera.far_clip;
    cam.width     = RENDER_W;
    cam.height    = RENDER_H;

    // 3. CPU: Frustum Cull
    e.active_indices.clear();
    mslgs::CullingConfig cull_cfg;
    cull_cfg.near_clip = cam.near_clip;
    cull_cfg.far_clip  = cam.far_clip;
    cull_cfg.enable_frustum = true;
    cull_cfg.enable_opacity = false;
    mslgs::frustum_cull(e.scene.hot_payloads, e.scene.count,
                        cam, cull_cfg, e.active_indices, e.cull_stats);

    // Debug output — first 3 successful frames or once per second on failure (max 5)
    static uint64_t debug_print_count = 0;
    static auto last_debug_time = std::chrono::high_resolution_clock::now();
    auto now_dbg = std::chrono::high_resolution_clock::now();
    bool should_print = (e.total_frames < 3) ||
        (e.active_indices.empty() &&
         std::chrono::duration<double>(now_dbg - last_debug_time).count() > 1.0 &&
         debug_print_count < 5);
    if (should_print) {
        last_debug_time = now_dbg;
        debug_print_count++;
        printf("[frame %llu] cull: %u/%zu alive (%.1f%%), "
               "depth=%u frustum=%u, eye=(%.1f,%.1f,%.1f)\n",
               e.total_frames, e.cull_stats.survived_count, e.scene.count,
               e.cull_stats.survival_rate(),
               e.cull_stats.culled_depth, e.cull_stats.culled_frustum,
               cam.position[0], cam.position[1], cam.position[2]);
    }

    if (e.active_indices.empty()) {
        e.frame_index++;
        return false;  // caller will clear drawable
    }

    // 4. CPU: SH color eval (DC-only for generated, full SH for PLY)
    mslgs::eval_sh_colors(e.scene.hot_payloads, e.scene.cold_payloads,
                          e.active_indices, cam.position, 0, nullptr, e.sh_stats);

    // 5. Sync base_color to Metal buffer
    mslgs::renderer_sync_base_color(
        e.scene.hot_payloads, e.hot_buffer,
        e.active_indices.data(), (uint32_t)e.active_indices.size());

    // 6. GPU sync: projection
    uint32_t num_active = (uint32_t)e.active_indices.size();
    uint32_t tile_size = 16;
    uint32_t num_tiles_x = (RENDER_W + tile_size - 1) / tile_size;
    uint32_t num_tiles_y = (RENDER_H + tile_size - 1) / tile_size;

    mslgs::ProjectionParamsCPU proj_params = {};
    float tan_fovx, tan_fovy, focal_x, focal_y, cx, cy;
    e.camera.fill_projection_params(proj_params.view_matrix, proj_params.proj_matrix,
                                    tan_fovx, tan_fovy, focal_x, focal_y, cx, cy);
    proj_params.tan_fovx     = tan_fovx;
    proj_params.tan_fovy     = tan_fovy;
    proj_params.focal_x      = focal_x;
    proj_params.focal_y      = focal_y;
    proj_params.principal_x  = cx;
    proj_params.principal_y  = cy;
    proj_params.img_width    = RENDER_W;
    proj_params.img_height   = RENDER_H;
    proj_params.num_gaussians = num_active;
    proj_params.tile_size    = tile_size;
    proj_params.num_tiles_x  = num_tiles_x;
    proj_params.num_tiles_y  = num_tiles_y;

    e.tile_counts.clear();
    int rc = mslgs::gpu_project_gaussians(
        e.scene.hot_payloads, e.hot_buffer,
        e.active_indices.data(), num_active,
        proj_params, e.tile_counts, e.proj_stats);

    if (e.total_frames < 3) {
        printf("[frame %llu] proj: rc=%d, active=%u, elapsed=%.2fms\n",
               e.total_frames, rc, num_active, e.proj_stats.elapsed_ms);
    }

    if (rc < 0) {
        e.frame_index++;
        return false;
    }

    // 7. CPU: prefix sum
    e.tile_offsets.clear();
    uint32_t total_inter = mslgs::cpu_prefix_sum_exclusive(
        e.tile_counts, e.tile_offsets);

    if (e.total_frames < 3) {
        printf("[frame %llu] prefix_sum: total_inter=%u, tiles=%zu\n",
               e.total_frames, total_inter, e.tile_counts.size());
    }

    if (total_inter == 0) {
        e.frame_index++;
        return false;
    }

    // 8. Allocate KV buffer
    rc = mslgs::metal_create_buffer(
        (size_t)total_inter * 8, e.kv_buffer);
    if (rc < 0) {
        e.frame_index++;
        return false;
    }

    // 9. Async submit (bin + sort + raster)
    mslgs::RendererConfig render_cfg;
    render_cfg.width     = RENDER_W;
    render_cfg.height    = RENDER_H;
    render_cfg.bg_r      = 0.0f;
    render_cfg.bg_g      = 0.0f;
    render_cfg.bg_b      = 0.0f;
    render_cfg.tile_size = tile_size;

    mslgs::AsyncRenderStats async_stats = {};
    rc = mslgs::renderer_async_submit(
        e.hot_buffer,
        e.active_indices.data(), num_active,
        proj_params, e.tile_counts, e.tile_offsets,
        total_inter, e.kv_buffer,
        render_cfg, slot, async_stats);

    if (e.total_frames < 3) {
        printf("[frame %llu] async_submit: rc=%d, submit_ms=%.2f\n",
               e.total_frames, rc, async_stats.submit_ms);
    }

    if (rc < 0) {
        e.frame_index++;
        return false;
    }

    // 10. Wait for this slot's GPU work to finish, then blit
    mslgs::renderer_async_wait_slot(slot);

    void* tex_ptr = mslgs::renderer_async_get_slot_texture(slot);
    if (tex_ptr && drawable_texture) {
        id<MTLTexture> src_tex = (__bridge id<MTLTexture>)tex_ptr;

        // Blit via render pass (fullscreen triangle shader)
        MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd.colorAttachments[0].texture     = drawable_texture;
        rpd.colorAttachments[0].loadAction  = MTLLoadActionDontCare;
        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;

        id<MTLRenderCommandEncoder> enc = [cmd_buf renderCommandEncoderWithDescriptor:rpd];
        [enc setRenderPipelineState:g_engine.blit_pipeline];
        [enc setFragmentTexture:src_tex atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [enc endEncoding];
    }

    // Timing
    auto t1 = std::chrono::high_resolution_clock::now();
    e.last_frame_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    e.total_frames++;

    // FPS counter (update every second)
    e.fps_accum_ms += e.last_frame_ms;
    e.fps_frame_count++;
    if (e.fps_accum_ms >= 1000.0) {
        e.display_fps = (double)e.fps_frame_count / (e.fps_accum_ms / 1000.0);
        e.fps_accum_ms = 0;
        e.fps_frame_count = 0;
    }

    e.frame_index++;
    return true;
}
// ============================================================================

@interface ViewerDelegate : NSObject <MTKViewDelegate>
@end

@implementation ViewerDelegate

- (void)mtkView:(nonnull MTKView *)view drawableSizeWillChange:(CGSize)size {
    // Viewport resize — 暂不处理 (固定分辨率)
}

- (void)drawInMTKView:(nonnull MTKView *)view {
    @autoreleasepool {
        id<CAMetalDrawable> drawable = [view currentDrawable];
        if (!drawable) return;

        id<MTLDevice> device = (__bridge id<MTLDevice>)mslgs::metal_get_device();
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)mslgs::metal_get_command_queue();
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];

        bool rendered = render_frame(drawable.texture, cmd_buf);

        if (!rendered) {
            // Clear to black if nothing was rendered
            MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
            rpd.colorAttachments[0].texture     = drawable.texture;
            rpd.colorAttachments[0].loadAction  = MTLLoadActionClear;
            rpd.colorAttachments[0].clearColor  = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);
            rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> enc = [cmd_buf renderCommandEncoderWithDescriptor:rpd];
            [enc endEncoding];
        }

        [cmd_buf presentDrawable:drawable];
        [cmd_buf commit];

        // 更新窗口标题
        if (g_engine.total_frames % 30 == 0) {
            NSString* title = [NSString stringWithFormat:
                @"MSL-GS Viewer | %zu Gaussians | %.1f FPS | %.1f ms | Active: %u",
                g_engine.scene.count, g_engine.display_fps,
                g_engine.last_frame_ms, g_engine.cull_stats.survived_count];
            dispatch_async(dispatch_get_main_queue(), ^{
                [[view window] setTitle:title];
            });
        }
    }
}

@end

// ============================================================================
// 自定义 NSView (键盘 + 鼠标事件)
// ============================================================================

@interface ViewerMTKView : MTKView
@end

@implementation ViewerMTKView

- (BOOL)acceptsFirstResponder { return YES; }

- (void)keyDown:(NSEvent *)event {
    uint16_t keyCode = [event keyCode];
    // Map key codes to ASCII
    NSString* chars = [event charactersIgnoringModifiers];
    if (chars.length > 0) {
        unichar uc = [chars characterAtIndex:0];
        if (uc < 256) g_engine.keys[(uint8_t)uc] = true;
    }
}

- (void)keyUp:(NSEvent *)event {
    NSString* chars = [event charactersIgnoringModifiers];
    if (chars.length > 0) {
        unichar uc = [chars characterAtIndex:0];
        if (uc < 256) g_engine.keys[(uint8_t)uc] = false;
    }
}

- (void)mouseDragged:(NSEvent *)event {
    float dx = (float)[event deltaX];
    float dy = (float)[event deltaY];
    g_engine.camera.on_mouse_drag(dx, dy, false);
}

- (void)rightMouseDragged:(NSEvent *)event {
    float dx = (float)[event deltaX];
    float dy = (float)[event deltaY];
    g_engine.camera.on_mouse_drag(dx, dy, true);
}

- (void)scrollWheel:(NSEvent *)event {
    float dy = (float)[event scrollingDeltaY];
    if ([event hasPreciseScrollingDeltas]) {
        dy *= 0.03f;  // trackpad scroll is much finer
    }
    g_engine.camera.on_scroll(dy);
}

@end

// ============================================================================
// AppDelegate
// ============================================================================

@interface AppDelegate : NSObject <NSApplicationDelegate>
@property (strong) NSWindow* window;
@property (strong) ViewerDelegate* viewerDelegate;
@end

@implementation AppDelegate

- (void)applicationDidFinishLaunching:(NSNotification *)notification {
    // 获取 Metal device
    id<MTLDevice> device = (__bridge id<MTLDevice>)mslgs::metal_get_device();

    // 窗口
    NSRect frame = NSMakeRect(100, 100, RENDER_W, RENDER_H);
    NSWindowStyleMask style = NSWindowStyleMaskTitled
                            | NSWindowStyleMaskClosable
                            | NSWindowStyleMaskMiniaturizable;
    self.window = [[NSWindow alloc] initWithContentRect:frame
                                    styleMask:style
                                    backing:NSBackingStoreBuffered
                                    defer:NO];
    [self.window setTitle:@"MSL-GS Viewer — Loading..."];

    // MTKView
    ViewerMTKView* mtkView = [[ViewerMTKView alloc] initWithFrame:frame device:device];
    mtkView.colorPixelFormat   = MTLPixelFormatBGRA8Unorm;
    mtkView.preferredFramesPerSecond = 60;
    mtkView.enableSetNeedsDisplay    = NO;  // 连续渲染模式
    mtkView.framebufferOnly          = YES;

    // 创建 blit pipeline
    g_engine.blit_pipeline = create_blit_pipeline(device, mtkView.colorPixelFormat);
    if (!g_engine.blit_pipeline) {
        fprintf(stderr, "[viewer] Blit PSO 创建失败, 退出\n");
        [NSApp terminate:nil];
        return;
    }

    // Delegate
    self.viewerDelegate = [[ViewerDelegate alloc] init];
    mtkView.delegate = self.viewerDelegate;

    [self.window setContentView:mtkView];
    [self.window makeKeyAndOrderFront:nil];
    [self.window makeFirstResponder:mtkView];

    printf("[viewer] 窗口就绪 — %ux%u\n", RENDER_W, RENDER_H);
}

- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication *)sender {
    return YES;
}

- (void)applicationWillTerminate:(NSNotification *)notification {
    printf("[viewer] 正在关闭...\n");

    // 释放 KV buffer
    if (g_engine.kv_buffer.handle) {
        mslgs::metal_release_buffer(g_engine.kv_buffer);
    }

    // 释放 Hot buffer
    if (g_engine.hot_buffer.handle) {
        mslgs::metal_release_buffer(g_engine.hot_buffer);
    }

    // 关闭渲染管线
    mslgs::renderer_async_shutdown();
    mslgs::gpu_sorter_shutdown();
    mslgs::gpu_projection_shutdown();

    // 释放场景
    if (g_engine.owns_scene) {
        mslgs::free_scene(g_engine.scene);
    }

    printf("[viewer] 已关闭\n");
}

@end

// ============================================================================
// main
// ============================================================================

int main(int argc, const char* argv[]) {
    @autoreleasepool {
        printf("╔══════════════════════════════════════════════════════════╗\n");
        printf("║  MSL-GS Step 7.1 — 纯血 Native 实时交互前端            ║\n");
        printf("╚══════════════════════════════════════════════════════════╝\n\n");

        // 解析命令行参数
        const char* ply_path = nullptr;
        if (argc >= 2) {
            ply_path = argv[1];
            printf("[viewer] PLY 文件: %s\n", ply_path);
        } else {
            printf("[viewer] 无 PLY 参数, 将生成 1M 随机高斯\n");
        }

        // Shader 目录: 从可执行文件中推导 or 使用环境变量
        const char* env_shader = getenv("MSLGS_SHADER_DIR");
        if (env_shader) {
            g_engine.shader_dir = env_shader;
        } else {
            // 假设 build/ 目录在工程根目录下
            // 由 CMake 定义 MSLGS_SHADER_DIR 宏
#ifdef MSLGS_VIEWER_SHADER_DIR
            g_engine.shader_dir = MSLGS_VIEWER_SHADER_DIR;
#else
            g_engine.shader_dir = "../shaders";
#endif
        }
        printf("[viewer] Shader 目录: %s\n", g_engine.shader_dir.c_str());

        // 初始化管线
        if (!init_pipeline(ply_path)) {
            fprintf(stderr, "[viewer] 管线初始化失败, 退出\n");
            return 1;
        }

        // 启动 Cocoa 事件循环
        NSApplication* app = [NSApplication sharedApplication];
        [app setActivationPolicy:NSApplicationActivationPolicyRegular];

        AppDelegate* delegate = [[AppDelegate alloc] init];
        [app setDelegate:delegate];

        // 创建菜单 (最小化: 仅 Quit)
        NSMenu* menubar = [[NSMenu alloc] init];
        NSMenuItem* appMenuItem = [[NSMenuItem alloc] init];
        [menubar addItem:appMenuItem];
        NSMenu* appMenu = [[NSMenu alloc] init];
        NSMenuItem* quitItem = [[NSMenuItem alloc]
            initWithTitle:@"Quit MSL-GS"
            action:@selector(terminate:)
            keyEquivalent:@"q"];
        [appMenu addItem:quitItem];
        [appMenuItem setSubmenu:appMenu];
        [app setMainMenu:menubar];

        [app activateIgnoringOtherApps:YES];
        [app run];
    }
    return 0;
}
