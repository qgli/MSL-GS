/**
 * @file shaders/rasterize.metal
 * @brief Imageblocks 光栅化 — 全屏三角形 Fragment Shader
 *
 * ===== 架构 =====
 *
 *   采用全屏三角形 (Fullscreen Triangle) + Fragment Shader 方案:
 *   - 顶点着色器: vertex_id 直接生成覆盖全屏的 NDC 三角形 (3 顶点)
 *   - 片段着色器: 每像素读取 Tile 级排好序的高斯列表, 执行体积渲染
 *
 * ===== 光栅化公式 (Front-to-Back Alpha 混合) =====
 *
 *   对每个前到后排列的高斯 i:
 *     dx = pixel_x - mean2d_x
 *     dy = pixel_y - mean2d_y
 *     Power = -0.5 * (conic_x * dx² + conic_z * dy² + 2 * conic_y * dx * dy)
 *     α_i = min(0.99, opacity * exp(Power))
 *     C_i = C_{i-1} + α_i * T_{i-1} * base_color_i
 *     T_i = T_{i-1} * (1 - α_i)
 *
 *   Early Out: T_i < 1/255 时终止混合循环
 *   背景: C_final += T_final * bg_color
 *
 * ===== Buffer 绑定 (Fragment) =====
 *
 *   [0] payloads     — HotPayload 数组 (stride=128, device buffer)
 *   [1] tile_offsets  — 独占前缀和 (每 tile 在 kv_buffer 中的起始位置)
 *   [2] tile_counts   — 每 tile 的高斯计数 (原始值, shader 内 K 截断)
 *   [3] kv_buffer     — 排好序的 TileSortEntry 数组
 *   [4] params        — RasterizeParams (constant)
 */

#include "common.h"

// Tile 大小常量 — 与投影/分发阶段一致
constant uint TILE_SIZE = 16;


// ============================================================================
// 顶点输出结构
// ============================================================================

struct VertexOut {
    float4 position [[position]];
};


// ============================================================================
// 全屏三角形顶点着色器
// ============================================================================
//
// 通过 vertex_id 直接生成覆盖全屏的 NDC 三角形:
//   vid 0: (-1, -1) → 左下角
//   vid 1: ( 3, -1) → 右侧延伸 (超出裁剪范围)
//   vid 2: (-1,  3) → 上方延伸 (超出裁剪范围)
//
// 这一个三角形完全覆盖 [-1,1]×[-1,1] 的 NDC 空间。
// Metal 光栅化器自动裁剪到视口范围, 为每个像素生成片段。

vertex VertexOut fullscreen_vertex(uint vid [[vertex_id]]) {
    VertexOut out;
    float2 pos = float2((vid == 1) ? 3.0 : -1.0,
                         (vid == 2) ? 3.0 : -1.0);
    out.position = float4(pos, 0.5, 1.0);
    return out;
}


// ============================================================================
// 光栅化片段着色器
// ============================================================================

fragment float4 rasterize_fragment(
    VertexOut                    in          [[stage_in]],
    device const uint8_t*        payloads    [[buffer(0)]],
    device const uint*           tile_offsets [[buffer(1)]],
    device const uint*           tile_counts [[buffer(2)]],
    device const TileSortEntry*  kv_buffer   [[buffer(3)]],
    constant RasterizeParams&    params      [[buffer(4)]]
) {
    // ── 像素坐标 ──
    // Metal 窗口坐标: in.position.xy 已包含 0.5 偏移 (像素中心)
    // 取整获得整数像素索引, 用于 Tile 查找
    uint px = uint(in.position.x);
    uint py = uint(in.position.y);

    // 边界检查
    if (px >= params.img_width || py >= params.img_height) {
        return float4(params.bg_r, params.bg_g, params.bg_b, 1.0);
    }

    // ── 计算所属 Tile ──
    uint tile_x = min(px / TILE_SIZE, params.num_tiles_x - 1);
    uint tile_y = min(py / TILE_SIZE, params.num_tiles_y - 1);
    uint tile_id = tile_y * params.num_tiles_x + tile_x;

    // ── 获取 Tile 中的高斯数 (K 截断保护) ──
    uint count = min(tile_counts[tile_id], params.max_gaussians_per_tile);
    uint base  = tile_offsets[tile_id];

    // ── Front-to-Back 体积渲染混合 ──
    float3 color = float3(0.0);
    float  T     = 1.0;     // 累积透射率

    // 像素坐标 (整数, 与 CUDA 3DGS 投影约定一致)
    float2 pixel = float2(float(px), float(py));

    for (uint i = 0; i < count; ++i) {
        // 读取排好序的 KV 对
        TileSortEntry entry = kv_buffer[base + i];
        uint idx = entry.index;

        // ── 从 HotPayload 读取属性 (stride=128) ──
        device const uint8_t* gbase = payloads + idx * HOT_PAYLOAD_STRIDE;

        float opacity = ((device const float*)(gbase + 12))[0];

        float3 base_color = float3(
            ((device const float*)(gbase + 40))[0],
            ((device const float*)(gbase + 40))[1],
            ((device const float*)(gbase + 40))[2]
        );

        float3 conic = float3(
            ((device const float*)(gbase + 52))[0],
            ((device const float*)(gbase + 52))[1],
            ((device const float*)(gbase + 52))[2]
        );

        float2 mean2d = float2(
            ((device const float*)(gbase + 64))[0],
            ((device const float*)(gbase + 64))[1]
        );

        // ── 高斯响应计算 ──
        float2 d = pixel - mean2d;
        float power = -0.5f * (conic.x * d.x * d.x
                              + conic.z * d.y * d.y
                              + 2.0f * conic.y * d.x * d.y);

        // 数值安全: power > 0 表示无效 (正定矩阵应保证 power ≤ 0)
        if (power > 0.0f) continue;

        float alpha = min(0.99f, opacity * exp(power));

        // 贡献过小, 跳过
        if (alpha < (1.0f / 255.0f)) continue;

        // ── Front-to-Back 混合 ──
        //   C_i = C_{i-1} + α_i * T_{i-1} * c_i
        //   T_i = T_{i-1} * (1 - α_i)
        color += alpha * T * base_color;
        T *= (1.0f - alpha);

        // ── Early Out: 透射率耗尽 ──
        if (T < (1.0f / 255.0f)) break;
    }

    // ── 背景混合: 剩余透射率混入背景色 ──
    color += T * float3(params.bg_r, params.bg_g, params.bg_b);

    return float4(color, 1.0);
}
