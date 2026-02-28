/**
 * @file types.h
 * @brief MSL-GS 核心数据结构定义
 *
 * 此文件定义了 3DGS 渲染管线中所有图元数据的内存布局。
 * 设计严格遵循《Apple Silicon Native 3DGS 引擎架构白皮书》第四章的规范。
 *
 * ===== 关键工程决策 =====
 *
 *   【为何不使用 simd_float3？】
 *   Apple 的 <simd/simd.h> 中 simd_float3 占 16 字节（含 4B 隐式 padding），
 *   alignof(simd_float3) = 16。若在结构体中使用 simd_float3，将导致字段间出现
 *   不可控的编译器插入 padding，破坏精确的 128 字节打包。
 *   实测验证（2026-02-28, Apple M1, clang 17）：
 *     sizeof(simd_float3) = 16, alignof(simd_float3) = 16
 *   因此，所有向量字段使用 float[N] 裸数组，保证逐字节可控的紧凑布局。
 *   在 Metal Shader 侧，对应使用 packed_float3（12B）而非 float3（16B）。
 *
 * ===== 核心设计原则 =====
 *
 *   1. 热冷隔离（Hot/Cold Separation）：GPU 渲染路径只触碰 HotPayload，
 *      高阶 SH 数据隔离于 ColdPayload，仅 CPU NEON 预处理访问。
 *   2. 缓存行对齐（Cache Line Alignment）：每个 HotPayload 精确占据一条
 *      Apple Silicon 128 字节缓存行，消除伪共享（False Sharing）。
 *   3. Metal/C++ 镜像（Mirror Layout）：此文件的结构体布局必须与
 *      shaders/common.h 中的 MSL 结构体逐字节对齐。
 *
 * ===== 内存布局图（GaussianHotPayload, 128 Bytes）=====
 *
 *   Offset  Size  Field               用途
 *   ──────  ────  ──────────────────  ─────────────────────────
 *   0       12    position            高斯中心 (x, y, z)
 *   12       4    opacity             不透明度 σ(α_raw)
 *   16      12    cov3d_col1          协方差上三角列1 (Σ11, Σ12, Σ13)
 *   28      12    cov3d_col2          协方差上三角列2 (Σ22, Σ23, Σ33)
 *   40      12    base_color          CPU 预计算的视角 RGB 颜色
 *   52      12    conic               逆协方差 (GPU 投影输出暂存)
 *   64       8    mean2d              屏幕坐标 (GPU 投影输出暂存)
 *   72       4    radius              像素空间 3σ 半径 (GPU 输出暂存)
 *   76       4    depth               相机空间深度 (GPU 输出暂存)
 *   80      48    _padding            填充至 128 字节边界
 *   ──────  ────
 *   Total: 128 Bytes
 *
 *   硬件实测验证（2026-02-28, Apple M1 16GB UMA）：
 *     hw.cachelinesize         = 128 bytes
 *     sizeof(HotPayload)       = 128 bytes
 *     alignof(HotPayload)      = 128 bytes
 *     aligned_alloc 逐元素验证 = ALL PASS (10/10 元素 mod128==0)
 */

#ifndef MSLGS_TYPES_H
#define MSLGS_TYPES_H

#include "platform.h"
#include <cstdint>
#include <cstddef>
#include <cstdlib>    // aligned_alloc, free
#include <cstring>    // memset
#include <type_traits>

// ============================================================================
// 内部宏（用于 static_assert 消息中的字符串化）
// ============================================================================
#define MSLGS_STRINGIFY_IMPL(x) #x
#define MSLGS_STRINGIFY(x) MSLGS_STRINGIFY_IMPL(x)

namespace mslgs {

// ============================================================================
// GaussianHotPayload — GPU 渲染路径专用热数据
// ============================================================================

/**
 * @brief 单个高斯图元的 GPU 热数据区
 *
 * 设计约束：
 *   - sizeof(GaussianHotPayload) == MSLGS_CACHE_LINE_SIZE  （编译期断言）
 *   - alignof(GaussianHotPayload) == MSLGS_CACHE_LINE_SIZE （编译期断言）
 *   - 所有向量字段使用 float[N] 裸数组（非 simd_float3），保证 12B 紧凑
 *   - 禁止任何虚函数表（vtable）指针
 *   - 禁止非 POD（Plain Old Data）成员
 *
 * 字段分为三区：
 *   [不可变区] position, opacity, cov3d_col1, cov3d_col2
 *              — 从 .ply 摄入后在帧间不变（仅训练模式下可变）
 *   [CPU 写区] base_color
 *              — 每帧由 CPU NEON SH 预计算更新
 *   [GPU 写区] conic, mean2d, radius, depth
 *              — 每帧由 GPU Projection Kernel 填充
 */
struct MSLGS_ALIGNAS GaussianHotPayload {
    // ── 不可变区 (44 Bytes) ──────────────────────────────────────────

    float position[3];       //  0-11:  高斯中心世界坐标 (x, y, z)
    float opacity;           // 12-15:  sigmoid 激活后的不透明度

    float cov3d_col1[3];    // 16-27:  3D 协方差矩阵上三角列1
                             //         (Σ11, Σ12, Σ13)
                             //         由 R·S·S^T·R^T 在摄入时预计算
    float cov3d_col2[3];    // 28-39:  3D 协方差矩阵上三角列2
                             //         (Σ22, Σ23, Σ33)

    // ── CPU 写区 (12 Bytes) ──────────────────────────────────────────

    float base_color[3];    // 40-51:  当前视角的 RGB 颜色
                             //         由 CPU NEON SH 预计算写入
                             //         UMA 共享内存，GPU 直接可见

    // ── GPU 写区 (20 Bytes) ──────────────────────────────────────────

    float conic[3];          // 52-63:  2D 逆协方差矩阵 (a, b, c)
                             //         由 GPU Projection Kernel 计算
    float mean2d[2];         // 64-71:  屏幕空间投影坐标 (u, v)
    float radius;            // 72-75:  像素空间 3σ 半径
    float depth;             // 76-79:  相机空间深度 z

    // ── 填充区 (48 Bytes) ────────────────────────────────────────────

    uint8_t _padding[48];   // 80-127: 填充至 128 字节边界
                             //         预留给未来扩展字段：
                             //         - Anti-aliasing 参数 (4B)
                             //         - 4D Gaussian 时序参数 (8B)
                             //         - LOD 层级标记 (4B)
                             //         - Tile range [start, end] (8B)
                             //         剩余 24B 仍可用
};

// ============================================================================
// 编译期布局断言 — 失败则立即阻止编译
// ============================================================================

static_assert(sizeof(GaussianHotPayload) == MSLGS_CACHE_LINE_SIZE,
    "GaussianHotPayload 大小必须精确等于缓存行大小");

static_assert(alignof(GaussianHotPayload) == MSLGS_CACHE_LINE_SIZE,
    "GaussianHotPayload 对齐必须等于缓存行大小");

// 逐字段偏移量断言（确保与 Metal Shader 侧的 packed_ 偏移完全一致）
static_assert(offsetof(GaussianHotPayload, position)   ==  0, "position off != 0");
static_assert(offsetof(GaussianHotPayload, opacity)     == 12, "opacity off != 12");
static_assert(offsetof(GaussianHotPayload, cov3d_col1)  == 16, "cov3d_col1 off != 16");
static_assert(offsetof(GaussianHotPayload, cov3d_col2)  == 28, "cov3d_col2 off != 28");
static_assert(offsetof(GaussianHotPayload, base_color)   == 40, "base_color off != 40");
static_assert(offsetof(GaussianHotPayload, conic)        == 52, "conic off != 52");
static_assert(offsetof(GaussianHotPayload, mean2d)       == 64, "mean2d off != 64");
static_assert(offsetof(GaussianHotPayload, radius)       == 72, "radius off != 72");
static_assert(offsetof(GaussianHotPayload, depth)        == 76, "depth off != 76");
static_assert(offsetof(GaussianHotPayload, _padding)     == 80, "_padding off != 80");

// POD 性质断言
static_assert(std::is_trivially_copyable_v<GaussianHotPayload>,
    "GaussianHotPayload 必须为 Trivially Copyable（可被 memcpy 安全复制）");
static_assert(std::is_standard_layout_v<GaussianHotPayload>,
    "GaussianHotPayload 必须为 Standard Layout（与 C/Metal 兼容）");


// ============================================================================
// GaussianColdPayload — CPU 专用冷数据（SH 系数存储）
// ============================================================================

/**
 * @brief 单个高斯图元的高阶球谐函数系数
 *
 * 存储于独立的连续内存阵列中（SoA 思想），仅由 CPU NEON 线程池访问。
 *
 * 3 阶 SH 包含：
 *   - DC (0阶): 3 × float (RGB) = 12 Bytes → 摄入时写入 HotPayload.base_color
 *   - 1阶:      3 方向 × 3 RGB =  9 × float
 *   - 2阶:      5 方向 × 3 RGB = 15 × float
 *   - 3阶:      7 方向 × 3 RGB = 21 × float
 *   - 高阶合计: 45 × float = 180 Bytes
 *
 * 不对 ColdPayload 施加 128B 对齐约束。
 * CPU 侧的访问模式为顺序扫描，硬件预取器可高效处理。
 */
struct GaussianColdPayload {
    float sh_rest[45];       // 高阶 SH 系数 (1~3阶, 共 45 × float)
                             // 内存布局: [R0,G0,B0, R1,G1,B1, ..., R14,G14,B14]
};

static_assert(sizeof(GaussianColdPayload) == 180,
    "GaussianColdPayload 应为 180 字节 (45 * 4B float)");

static_assert(std::is_trivially_copyable_v<GaussianColdPayload>,
    "GaussianColdPayload 必须为 Trivially Copyable");


// ============================================================================
// 辅助工具函数
// ============================================================================

/**
 * @brief 分配对齐的 GaussianHotPayload 数组
 *
 * 使用 aligned_alloc 确保首元素地址对齐到 MSLGS_CACHE_LINE_SIZE。
 * 由于 sizeof == MSLGS_CACHE_LINE_SIZE，后续元素自动满足对齐。
 * 分配的内存已零初始化（memset 0）。
 *
 * @param count 图元数量
 * @return 对齐的内存指针。调用者负责通过 free() 释放。失败返回 nullptr。
 */
inline GaussianHotPayload* allocate_hot_payload(size_t count) {
    if (count == 0) return nullptr;
    size_t total_bytes = count * sizeof(GaussianHotPayload);
    void* ptr = aligned_alloc(MSLGS_CACHE_LINE_SIZE, total_bytes);
    if (ptr) {
        memset(ptr, 0, total_bytes);
    }
    return static_cast<GaussianHotPayload*>(ptr);
}

/**
 * @brief 分配 GaussianColdPayload 数组
 *
 * @param count 图元数量
 * @return 堆内存指针。调用者负责通过 free() 释放。
 */
inline GaussianColdPayload* allocate_cold_payload(size_t count) {
    if (count == 0) return nullptr;
    size_t total_bytes = count * sizeof(GaussianColdPayload);
    void* ptr = malloc(total_bytes);
    if (ptr) {
        memset(ptr, 0, total_bytes);
    }
    return static_cast<GaussianColdPayload*>(ptr);
}

/**
 * @brief 验证 HotPayload 数组中每个元素的地址对齐
 *
 * @param payload 数组首指针
 * @param count   元素数量
 * @return true 若所有元素的地址都对齐到 MSLGS_CACHE_LINE_SIZE
 */
inline bool verify_alignment(const GaussianHotPayload* payload, size_t count) {
    if (!payload) return false;
    for (size_t i = 0; i < count; ++i) {
        uintptr_t addr = reinterpret_cast<uintptr_t>(&payload[i]);
        if (addr % MSLGS_CACHE_LINE_SIZE != 0) {
            return false;
        }
    }
    return true;
}

}  // namespace mslgs

#endif  // MSLGS_TYPES_H
