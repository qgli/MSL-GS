/**
 * @file shaders/bitonic_sort.metal
 * @brief Threadgroup 片上双调排序 Compute Shader
 *
 * ===== 算法 =====
 *
 *   每个 Tile 一个 Threadgroup, K=1024 个线程。
 *
 *   1. 加载: thread[i] 从全局 kv_buffer 加载第 i 个 KV 对到片上共享内存
 *      空位填充哨兵 (FLT_MAX, 0xFFFFFFFF)
 *   2. 排序: 就地执行 O(n·log²n) 双调排序网络
 *      - 外层循环: k = 2,4,8,...,1024 (10 级)
 *      - 内层循环: j = k/2, k/4, ..., 1
 *      - 每步: 每对线程 (i, i^j) 比较交换, 由 i 较小者执行
 *      - 方向: (i & k)==0 → 升序, 否则降序
 *      - threadgroup_barrier(mem_flags::mem_threadgroup) 同步
 *   3. 写回: 仅前 count 个有效条目写回全局内存
 *
 *   排序方向: 深度升序 (前到后), 满足 3DGS Alpha 混合要求
 *
 * ===== Buffer 绑定 =====
 *
 *   [0] tile_offsets    — 独占前缀和: 各 tile 在 kv_buffer 中的起始位置
 *   [1] tile_counts     — 各 tile 的有效高斯数 (已截断至 K)
 *   [2] kv_buffer       — TileSortEntry 数组 (就地排序)
 *   [3] num_tiles       — Tile 总数 (constant)
 *
 * ===== Threadgroup 配置 =====
 *
 *   dispatchThreadgroups: (num_tiles, 1, 1)
 *   threadsPerThreadgroup: (K, 1, 1)        K = 1024
 *   片上共享内存: 2 × K × 4B = 8KB  (远小于 32KB 上限)
 */

#include "common.h"

// 排序网络宽度 — 必须为 2 的幂
constant uint K_SORT = 1024;

// 哨兵值: 无穷深度, 无效索引 — 自然沉底
constant float SENTINEL_DEPTH = 3.402823e+38f;
constant uint  SENTINEL_INDEX = 0xFFFFFFFF;


kernel void bitonic_sort_tiles(
    device const uint*         tile_offsets   [[buffer(0)]],
    device const uint*         tile_counts    [[buffer(1)]],
    device TileSortEntry*      kv_buffer      [[buffer(2)]],
    constant uint&             num_tiles      [[buffer(3)]],
    uint                       tile_id        [[threadgroup_position_in_grid]],
    uint                       local_id       [[thread_index_in_threadgroup]]
) {
    // ── 边界检查 ──
    if (tile_id >= num_tiles) return;

    uint count = tile_counts[tile_id];
    uint base  = tile_offsets[tile_id];

    // ── 阶段 1: 加载到片上共享内存 ──
    threadgroup float shared_depth[K_SORT];
    threadgroup uint  shared_index[K_SORT];

    if (local_id < count) {
        shared_depth[local_id] = kv_buffer[base + local_id].depth;
        shared_index[local_id] = kv_buffer[base + local_id].index;
    } else {
        // 哨兵填充: 深度极大值自然排到末尾
        shared_depth[local_id] = SENTINEL_DEPTH;
        shared_index[local_id] = SENTINEL_INDEX;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 少于 2 个元素无需排序
    if (count <= 1) return;

    // ── 阶段 2: 双调排序网络 (升序 = 前到后) ──
    //
    // 对 K_SORT 个元素执行完整双调排序:
    //   外层 k: 当前合并的子序列长度 (2→K_SORT, 10 级)
    //   内层 j: 比较距离 (k/2→1)
    //   每步: 线程 i 与线程 i^j 配对, 仅 i < partner 者执行比较交换
    //
    for (uint k = 2; k <= K_SORT; k <<= 1) {
        for (uint j = k >> 1; j > 0; j >>= 1) {
            uint partner = local_id ^ j;

            // 仅 local_id < partner 的线程执行, 避免重复交换
            if (partner > local_id) {
                // 排序方向: (local_id & k)==0 → 升序, 否则降序
                bool ascending = ((local_id & k) == 0);

                float d_lo = shared_depth[local_id];
                float d_hi = shared_depth[partner];

                // 升序时: 小值在低位, 大值在高位 → 若颠倒则交换
                // 降序时: 大值在低位, 小值在高位 → 若颠倒则交换
                bool need_swap = ascending ? (d_lo > d_hi) : (d_lo < d_hi);

                if (need_swap) {
                    // 交换深度
                    shared_depth[local_id] = d_hi;
                    shared_depth[partner]  = d_lo;
                    // 交换索引
                    uint i_lo = shared_index[local_id];
                    shared_index[local_id] = shared_index[partner];
                    shared_index[partner]  = i_lo;
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // ── 阶段 3: 写回全局内存 (仅有效条目) ──
    if (local_id < count) {
        kv_buffer[base + local_id].depth = shared_depth[local_id];
        kv_buffer[base + local_id].index = shared_index[local_id];
    }
}
