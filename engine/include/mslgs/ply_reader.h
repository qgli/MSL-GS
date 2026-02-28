/**
 * @file ply_reader.h
 * @brief 零拷贝 mmap PLY 解析器（标准 3DGS 格式）
 *
 * 此模块实现了对标准 3DGS 训练产出 .ply 文件的高性能内存映射读取。
 * 彻底摒弃基于流（Stream I/O）的逐行读取，使用 POSIX mmap 将整个文件
 * 直接映射到虚拟地址空间，由操作系统的页缓存（Page Cache）负责磁盘 I/O。
 *
 * ===== 支持的 PLY 格式 =====
 *
 *   格式:   binary_little_endian 1.0
 *   元素:   vertex (含以下 62 个 float32 属性)
 *
 *   属性顺序 (与 Metal-GS/minGS save_ply 一致):
 *     [0]  x          [1]  y          [2]  z
 *     [3]  nx         [4]  ny         [5]  nz          (法线，通常为 0)
 *     [6]  f_dc_0     [7]  f_dc_1     [8]  f_dc_2      (SH DC)
 *     [9]  f_rest_0   ...  [53] f_rest_44              (SH 高阶)
 *     [54] opacity                                      (对数空间)
 *     [55] scale_0    [56] scale_1    [57] scale_2      (对数空间)
 *     [58] rot_0      [59] rot_1      [60] rot_2  [61] rot_3  (四元数 w,x,y,z)
 *
 * ===== 摄入流程 =====
 *
 *   1. mmap 映射整个文件
 *   2. 解析 ASCII 头部，获取顶点数和属性列表
 *   3. 验证属性完整性（62 个 float 属性）
 *   4. 一次全表遍历:
 *      a. position → HotPayload.position
 *      b. sigmoid(opacity) → HotPayload.opacity
 *      c. quat + exp(scale) → cov3d → HotPayload.cov3d_col1/col2
 *      d. SH_C0 * f_dc + 0.5 → HotPayload.base_color (初始视角无关基色)
 *      e. f_rest[45] → ColdPayload.sh_rest
 *      f. 零初始化 GPU 输出字段 (conic, mean2d, radius, depth)
 *   5. munmap 释放映射
 *
 * ===== 线程安全性 =====
 *
 *   PLY 读取为单次摄入操作，非线程安全（无需并发读取）。
 *   摄入完成后的 HotPayload/ColdPayload 内存池为只读共享安全。
 */

#ifndef MSLGS_PLY_READER_H
#define MSLGS_PLY_READER_H

#include "types.h"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mslgs {

// ============================================================================
// PLY 头部解析结果
// ============================================================================

/**
 * @brief PLY 文件属性描述符
 */
struct PlyProperty {
    std::string name;        ///< 属性名 (e.g., "x", "f_dc_0", "rot_3")
    std::string type;        ///< 属性类型 (e.g., "float")
};

/**
 * @brief PLY 头部解析结果
 */
struct PlyHeader {
    size_t vertex_count;            ///< 顶点数量
    size_t header_size_bytes;       ///< 头部总字节数（含 "end_header\n"）
    size_t properties_per_vertex;   ///< 每个顶点的属性数量
    size_t vertex_stride_bytes;     ///< 每个顶点的字节步长
    std::vector<PlyProperty> properties;  ///< 属性列表

    bool is_binary_little_endian;   ///< 是否为 binary_little_endian 格式
    bool has_all_3dgs_properties;   ///< 是否包含完整的 3DGS 62 个属性

    // 关键属性在属性列表中的索引偏移（以 float 为单位）
    int idx_x;           ///< position x 的属性索引
    int idx_opacity;     ///< opacity 的属性索引
    int idx_f_dc_0;      ///< f_dc_0 的属性索引
    int idx_f_rest_0;    ///< f_rest_0 的属性索引
    int idx_scale_0;     ///< scale_0 的属性索引
    int idx_rot_0;       ///< rot_0 的属性索引
};

// ============================================================================
// PLY 摄入结果
// ============================================================================

/**
 * @brief PLY 摄入后的高斯图元场景数据
 *
 * 持有完整的 Hot/Cold 内存池所有权。调用者通过 free_scene() 释放。
 */
struct GaussianScene {
    GaussianHotPayload* hot_payloads;    ///< 128B 对齐的热数据池
    GaussianColdPayload* cold_payloads;  ///< 冷数据池 (SH 高阶)
    size_t count;                         ///< 图元数量

    // 摄入统计（用于诊断）
    float opacity_min;
    float opacity_max;
    float opacity_mean;

    float scale_min;    ///< min(exp(scale)) 所有轴
    float scale_max;    ///< max(exp(scale)) 所有轴

    float position_bbox_min[3];   ///< 场景包围盒最小角
    float position_bbox_max[3];   ///< 场景包围盒最大角
};

// ============================================================================
// 公开 API
// ============================================================================

/**
 * @brief 解析 PLY 文件头部（不读取顶点数据）
 *
 * @param filepath .ply 文件路径
 * @param out_header 输出的头部解析结果
 * @return 0 成功, 负值错误码
 *
 * 错误码:
 *   -1: 文件无法打开
 *   -2: 不是有效的 PLY 文件（缺少 "ply" 魔数）
 *   -3: 不是 binary_little_endian 格式
 *   -4: 缺少 vertex 元素
 *   -5: 属性不完整（缺少 3DGS 标准属性）
 */
int parse_ply_header(const std::string& filepath, PlyHeader& out_header);

/**
 * @brief 从 PLY 文件执行完整的 mmap 零拷贝摄入
 *
 * 一次性完成文件映射、头部解析、数据转换、内存池填充、统计计算。
 *
 * @param filepath .ply 文件路径
 * @param out_scene 输出的场景数据（调用者负责通过 free_scene() 释放）
 * @return 0 成功, 负值错误码
 *
 * 错误码:
 *   -1~-5: 同 parse_ply_header
 *   -10: mmap 失败
 *   -11: 内存分配失败 (aligned_alloc/malloc)
 *   -12: 文件大小与头部声明不符
 */
int ingest_ply(const std::string& filepath, GaussianScene& out_scene);

/**
 * @brief 释放 GaussianScene 持有的所有内存
 */
void free_scene(GaussianScene& scene);

/**
 * @brief 打印 PLY 头部信息摘要（用于调试）
 */
void print_ply_header(const PlyHeader& header);

/**
 * @brief 打印场景摄入统计（用于调试）
 */
void print_scene_stats(const GaussianScene& scene);

}  // namespace mslgs

#endif  // MSLGS_PLY_READER_H
