/**
 * @file blit.metal
 * @brief 全屏 Blit Shader — 将 offscreen texture 复制到 drawable
 *
 * Step 7.1: 极简全屏三角形 + texture sample, 用于将
 * Renderer 的 RGBA8Unorm slot texture 呈现到 MTKView drawable。
 */

#include <metal_stdlib>
using namespace metal;

struct BlitVertexOut {
    float4 position [[position]];
    float2 texcoord;
};

vertex BlitVertexOut blit_vertex(uint vid [[vertex_id]]) {
    // 全屏三角形: 3 顶点覆盖 [-1,1] NDC
    float2 positions[3] = {
        float2(-1.0, -1.0),
        float2( 3.0, -1.0),
        float2(-1.0,  3.0)
    };
    BlitVertexOut out;
    out.position = float4(positions[vid], 0.0, 1.0);
    // NDC → UV: y 翻转 (Metal texture origin = top-left)
    out.texcoord = float2(
        (positions[vid].x + 1.0) * 0.5,
        1.0 - (positions[vid].y + 1.0) * 0.5
    );
    return out;
}

fragment float4 blit_fragment(BlitVertexOut in [[stage_in]],
                              texture2d<float> tex [[texture(0)]]) {
    constexpr sampler s(filter::nearest);
    return tex.sample(s, in.texcoord);
}
