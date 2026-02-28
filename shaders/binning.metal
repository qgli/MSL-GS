/**
 * @file shaders/binning.metal
 * @brief GPU 空间分发 Compute Shader — Tile 级 KV 散射
 *
 * ===== 算法 =====
 *
 *   对每个存活高斯 g:
 *     1. 从 HotPayload GPU 写区读取 mean2d, radius, depth
 *     2. 计算 g 覆盖的 tile 矩形范围 [tile_min, tile_max]
 *     3. 对范围内每个 tile t:
 *        a. local_offset = atomic_fetch_add(tile_write_counts[t], 1)
 *        b. 若 local_offset >= K (1024 截断), 跳过
 *        c. 写入 kv_buffer[tile_offsets[t] + local_offset] = {depth, index}
 *
 *   K=1024 硬截断保护: 确保不写越界, 同时保证双调排序的 Threadgroup 大小
 *
 * ===== Buffer 绑定 =====
 *
 *   [0] payloads        — HotPayload 数组 (stride=128, 读 GPU 写区)
 *   [1] params          — ProjectionParams (constant)
 *   [2] active_indices  — 存活高斯索引
 *   [3] tile_offsets    — 独占前缀和结果
 *   [4] tile_write_counts — 每 tile 写入计数 (atomic, 零初始化)
 *   [5] kv_buffer       — 输出 TileSortEntry 数组
 */

#include "common.h"

// 每 Tile 最大高斯数 — 与 C++ 侧 MAX_GAUSSIANS_PER_TILE 一致
constant uint K_MAX = 1024;


kernel void tile_binning(
    device const uint8_t*      payloads          [[buffer(0)]],
    constant ProjectionParams& params            [[buffer(1)]],
    device const uint*         active_indices    [[buffer(2)]],
    device const uint*         tile_offsets      [[buffer(3)]],
    device atomic_uint*        tile_write_counts [[buffer(4)]],
    device TileSortEntry*      kv_buffer         [[buffer(5)]],
    uint                       tid               [[thread_position_in_grid]]
) {
    if (tid >= params.num_gaussians) return;

    uint idx = active_indices[tid];

    // ── 读取 GPU 写区 (由 projection_and_binning 填充) ──
    device const uint8_t* base = payloads + idx * HOT_PAYLOAD_STRIDE;
    device const float* mean2d_ptr = (device const float*)(base + 64);
    device const float* rad_ptr    = (device const float*)(base + 72);
    device const float* depth_ptr  = (device const float*)(base + 76);

    float u            = mean2d_ptr[0];
    float v            = mean2d_ptr[1];
    float pixel_radius = *rad_ptr;
    float depth        = *depth_ptr;

    // 跳过被投影阶段剔除的高斯 (radius == 0)
    if (pixel_radius <= 0.0f) return;

    // ── Tile 覆盖范围计算 (与 projection.metal Step 10 一致) ──
    float tile_sz = float(params.tile_size);
    int tile_min_x = max(0, int(floor((u - pixel_radius) / tile_sz)));
    int tile_min_y = max(0, int(floor((v - pixel_radius) / tile_sz)));
    int tile_max_x = min(int(params.num_tiles_x) - 1,
                         int(floor((u + pixel_radius) / tile_sz)));
    int tile_max_y = min(int(params.num_tiles_y) - 1,
                         int(floor((v + pixel_radius) / tile_sz)));

    // ── 散射 KV 对到全局缓冲区 ──
    for (int ty = tile_min_y; ty <= tile_max_y; ++ty) {
        for (int tx = tile_min_x; tx <= tile_max_x; ++tx) {
            uint tile_id = uint(ty) * params.num_tiles_x + uint(tx);

            // 原子递增获取写入槽位
            uint local_offset = atomic_fetch_add_explicit(
                &tile_write_counts[tile_id], 1u, memory_order_relaxed);

            // K 截断: 超过上限则丢弃
            if (local_offset >= K_MAX) continue;

            // 写入 (depth, index) 键值对
            uint global_offset = tile_offsets[tile_id] + local_offset;
            kv_buffer[global_offset].depth = depth;
            kv_buffer[global_offset].index = idx;
        }
    }
}
