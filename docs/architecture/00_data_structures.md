# 00_data_structures — 数据结构对齐设计文档

**模块**：engine/include/mslgs/types.h + shaders/common.h  
**状态**：已实现并通过验证 ✓  
**日期**：2026-02-28  
**硬件**：Apple M1 (4P+4E), 16GB UMA, hw.cachelinesize=128

---

## 1. 设计决策记录

### 1.1 为何不使用 `simd_float3`

| 类型 | sizeof | alignof | 适合 Buffer 打包？ |
|------|--------|---------|-------------------|
| `simd_float3` | **16** | **16** | ❌ 隐含 4B padding，破坏紧凑布局 |
| `float[3]` | 12 | 4 | ✅ 逐字节可控 |
| MSL `packed_float3` | 12 | 4 | ✅ Metal 侧的紧凑对应 |
| MSL `float3` | 16 | 16 | ❌ 与 simd_float3 相同问题 |

**结论**：C++ 侧全部使用 `float[N]` 裸数组，Metal Shader 侧使用 `packed_float3`。

### 1.2 128 字节对齐的数学论证

白皮书要求 GaussianHotPayload 精确占据一条 Apple Silicon 缓存行：

```
有效字段:
  position[3]    = 12B   (offset  0)
  opacity        =  4B   (offset 12)
  cov3d_col1[3]  = 12B   (offset 16)
  cov3d_col2[3]  = 12B   (offset 28)
  base_color[3]  = 12B   (offset 40)
  conic[3]       = 12B   (offset 52)
  mean2d[2]      =  8B   (offset 64)
  radius         =  4B   (offset 72)
  depth          =  4B   (offset 76)
  ──────────────────────
  有效合计        = 80B

  _padding[48]   = 48B   (offset 80)
  ──────────────────────
  总计            = 128B = 1 Cache Line
```

### 1.3 Padding 扩展预算

48 字节 padding 中的扩展预留：

| 字段 | 大小 | 用途 | 优先级 |
|------|------|------|--------|
| `tile_range[2]` | 8B | Tile 起止索引 | P0 (Binning 阶段需要) |
| `aa_factor` | 4B | 抗锯齿缩放因子 | P1 |
| `sh_degree` | 4B | 当前图元 SH 阶数 | P1 |
| `timestamp` | 4B | 4D Gaussian 时间参数 | P2 |
| `lod_level` | 4B | LOD 层级标记 | P2 |
| — | 24B | 未来预留 | — |

---

## 2. 实测验证结果

### 2.1 编译期断言（全通过）

编译器在编译 `test_alignment.cpp` 时静态验证了：
- `sizeof(GaussianHotPayload) == 128`
- `alignof(GaussianHotPayload) == 128`
- 10 个字段偏移量全部精确匹配
- `is_trivially_copyable_v` 和 `is_standard_layout_v` 均为 true

### 2.2 运行期验证（27/27 全通过）

```
── 测试组 1: 编译期大小与对齐 ──
  [通过] sizeof(HotPayload) == CACHE_LINE_SIZE (值=128)
  [通过] alignof(HotPayload) == CACHE_LINE_SIZE (值=128)

── 测试组 2: 字段偏移量验证 ──
  position @ 0, opacity @ 12, cov3d_col1 @ 16, cov3d_col2 @ 28
  base_color @ 40, conic @ 52, mean2d @ 64, radius @ 72
  depth @ 76, _padding @ 80  —— 全部通过

── 测试组 3: 小规模对齐 (100 元素) ──
  相邻元素步长 = 128B —— 通过

── 测试组 4: 大规模分配 (1,000,000 图元) ──
  Hot: 122 MB, Cold: 171 MB, 总计: 293 MB
  抽样对齐验证 —— 通过

── 测试组 7: 硬件缓存行一致性 ──
  hw.cachelinesize = 128B == MSLGS_CACHE_LINE_SIZE —— 通过
```

### 2.3 内存容量评估

| 图元数量 | Hot Payload | Cold Payload | 总计 | 占 16GB 比例 |
|----------|-------------|-------------|------|-------------|
| 100K | 12.2 MB | 17.2 MB | 29.4 MB | 0.18% |
| 500K | 61.0 MB | 85.8 MB | 146.8 MB | 0.9% |
| 1M | 122.1 MB | 171.7 MB | 293.7 MB | 1.8% |
| 5M | 610.4 MB | 858.3 MB | 1468.7 MB | 9.0% |

**结论**：500 万图元场景消耗约 1.5GB，在 16GB UMA 上可行但已接近舒适区边界（考虑 GPU 渲染缓冲、排序中间产物等需额外 ~2GB）。

---

## 3. Metal Shader 镜像合约

C++ 的 `GaussianHotPayload` 与 MSL 的 `GaussianHotPayload`（定义于 `shaders/common.h`）构成镜像合约：

- C++ `float[3]` ↔ MSL `packed_float3`（均为 12 字节，4 字节对齐）
- C++ `float[2]` ↔ MSL `packed_float2`（均为 8 字节）
- C++ `float` ↔ MSL `float`（4 字节）
- 数组步长通过 `HOT_PAYLOAD_STRIDE = 128` 常量控制

**在 GPU Buffer 绑定时，通过 stride 参数（而非依赖 MSL sizeof）来索引数组元素**，确保 48B padding 被正确跳过。
