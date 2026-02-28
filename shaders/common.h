/**
 * @file shaders/common.h
 * @brief Metal Shader 侧的共享类型定义
 *
 * 此文件与 engine/include/mslgs/types.h 形成"镜像对"。
 * 两者的内存布局必须逐字节一致。
 *
 * MSL 的 packed_float3 = 12 字节（无 padding），
 * 对应 C++ 侧的 float[3]。
 *
 * 在 Metal Shader 中通过 #include "common.h" 引入。
 */

#ifndef MSLGS_SHADER_COMMON_H
#define MSLGS_SHADER_COMMON_H

#include <metal_stdlib>
using namespace metal;

// ============================================================================
// GaussianHotPayload — 与 C++ 侧 mslgs::GaussianHotPayload 逐字节镜像
// ============================================================================

struct GaussianHotPayload {
    // 不可变区 (44 Bytes)
    packed_float3 position;       //  0-11:  世界坐标 (x, y, z)
    float         opacity;        // 12-15:  不透明度

    packed_float3 cov3d_col1;     // 16-27:  协方差上三角列1
    packed_float3 cov3d_col2;     // 28-39:  协方差上三角列2

    // CPU 写区 (12 Bytes)
    packed_float3 base_color;     // 40-51:  视角 RGB 颜色

    // GPU 写区 (20 Bytes)
    packed_float3 conic;          // 52-63:  逆协方差 2D
    packed_float2 mean2d;         // 64-71:  屏幕坐标
    float         radius;         // 72-75:  像素半径
    float         depth;          // 76-79:  相机深度

    // 填充 (48 Bytes)
    // Metal 不需要显式 padding，但声明它以保证 sizeof 一致性
    // 注意：在 buffer 绑定中通过 stride=128 来控制数组步长
};

// 编译期断言（MSL 支持 static_assert）
static_assert(sizeof(GaussianHotPayload) == 80,
    "GaussianHotPayload 有效区应为 80 字节 (不含 padding)");

// 常量定义
constant uint CACHE_LINE_SIZE = 128;
constant uint HOT_PAYLOAD_STRIDE = 128;  // 数组步长（含 padding）


// ============================================================================
// Tile 排序用的紧凑键值对
// ============================================================================

struct TileSortEntry {
    float    depth;     // 排序键：相机空间深度
    uint32_t index;     // 值：图元在 HotPayload 数组中的全局索引
};

static_assert(sizeof(TileSortEntry) == 8, "TileSortEntry 应为 8 字节");


// ============================================================================
// 渲染参数常量缓冲区（通过 setBytes 传入）
// ============================================================================

struct ProjectionParams {
    float4x4 view_matrix;        // 视口矩阵
    float4x4 proj_matrix;        // 投影矩阵
    float    tan_fovx;
    float    tan_fovy;
    float    focal_x;
    float    focal_y;
    float    principal_x;
    float    principal_y;
    uint     img_width;
    uint     img_height;
    uint     num_gaussians;
    uint     tile_size;           // 通常 16
    uint     num_tiles_x;
    uint     num_tiles_y;
};

struct RasterizeParams {
    uint  img_width;
    uint  img_height;
    uint  num_tiles_x;
    uint  num_tiles_y;
    float bg_r, bg_g, bg_b;
    uint  max_gaussians_per_tile;   // K 上限，超过则截断
};

#endif  // MSLGS_SHADER_COMMON_H
