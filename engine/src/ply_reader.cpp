/**
 * @file ply_reader.cpp
 * @brief 零拷贝 mmap PLY 解析器实现
 *
 * 使用 POSIX mmap 直接将 .ply 二进制文件映射到虚拟地址空间，
 * 在一次全表遍历中完成数据转换与 Hot/Cold 内存池填充。
 */

#include "mslgs/ply_reader.h"
#include "mslgs/covariance.h"
#include "mslgs/platform.h"

#include <cstdio>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <limits>

// POSIX mmap
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

namespace mslgs {

// ============================================================================
// 内部常量：标准 3DGS PLY 属性名列表
// ============================================================================

// 标准 3DGS PLY 包含 62 个 float32 属性
static constexpr size_t EXPECTED_3DGS_PROPERTY_COUNT = 62;
static constexpr size_t FLOAT32_SIZE = 4;

// 期望属性名（按标准顺序）
static const char* REQUIRED_PROPERTIES[] = {
    "x", "y", "z",
    "nx", "ny", "nz",
    "f_dc_0", "f_dc_1", "f_dc_2",
    // f_rest_0 ~ f_rest_44 在验证时动态检查
    "opacity",
    "scale_0", "scale_1", "scale_2",
    "rot_0", "rot_1", "rot_2", "rot_3"
};

// ============================================================================
// 头部解析辅助函数
// ============================================================================

/**
 * @brief 在内存中查找 PLY 属性名对应的索引
 */
static int find_property_index(const std::vector<PlyProperty>& props,
                               const std::string& name) {
    for (size_t i = 0; i < props.size(); ++i) {
        if (props[i].name == name) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

// ============================================================================
// parse_ply_header
// ============================================================================

int parse_ply_header(const std::string& filepath, PlyHeader& out_header) {
    FILE* f = fopen(filepath.c_str(), "rb");
    if (!f) return -1;

    // 初始化头部
    out_header = {};
    out_header.is_binary_little_endian = false;
    out_header.has_all_3dgs_properties = false;

    char line_buf[512];
    bool found_magic = false;
    bool found_format = false;
    bool in_vertex_element = false;
    size_t header_bytes = 0;

    while (fgets(line_buf, sizeof(line_buf), f)) {
        // 追踪头部大小
        size_t line_len = strlen(line_buf);

        // 移除尾部换行/回车
        while (line_len > 0 && (line_buf[line_len-1]=='\n' || line_buf[line_len-1]=='\r')) {
            line_buf[--line_len] = '\0';
        }

        // "ply" 魔数
        if (!found_magic) {
            if (strcmp(line_buf, "ply") == 0) {
                found_magic = true;
                header_bytes += line_len + 1;  // +1 for \n
                continue;
            } else {
                fclose(f);
                return -2;
            }
        }

        header_bytes += line_len + 1;  // +1 for \n

        // "end_header"
        if (strcmp(line_buf, "end_header") == 0) {
            out_header.header_size_bytes = header_bytes;
            break;
        }

        // "format binary_little_endian 1.0"
        if (strncmp(line_buf, "format ", 7) == 0) {
            if (strstr(line_buf, "binary_little_endian")) {
                found_format = true;
                out_header.is_binary_little_endian = true;
            } else {
                fclose(f);
                return -3;
            }
            continue;
        }

        // "element vertex N"
        if (strncmp(line_buf, "element vertex ", 15) == 0) {
            out_header.vertex_count = static_cast<size_t>(
                strtoull(line_buf + 15, nullptr, 10));
            in_vertex_element = true;
            continue;
        }

        // 其他 element: 退出 vertex 属性区域
        if (strncmp(line_buf, "element ", 8) == 0) {
            in_vertex_element = false;
            continue;
        }

        // "property float name"
        if (in_vertex_element && strncmp(line_buf, "property ", 9) == 0) {
            // 解析: "property <type> <name>"
            char type_buf[64] = {};
            char name_buf[128] = {};
            if (sscanf(line_buf, "property %63s %127s", type_buf, name_buf) == 2) {
                PlyProperty prop;
                prop.name = name_buf;
                prop.type = type_buf;
                out_header.properties.push_back(prop);
            }
            continue;
        }

        // "comment ..." — 忽略
        // "obj_info ..." — 忽略
    }

    fclose(f);

    if (!found_magic) return -2;
    if (!found_format) return -3;
    if (out_header.vertex_count == 0) return -4;

    // 计算步长
    out_header.properties_per_vertex = out_header.properties.size();
    out_header.vertex_stride_bytes =
        out_header.properties_per_vertex * FLOAT32_SIZE;

    // 查找关键属性索引
    out_header.idx_x = find_property_index(out_header.properties, "x");
    out_header.idx_opacity = find_property_index(out_header.properties, "opacity");
    out_header.idx_f_dc_0 = find_property_index(out_header.properties, "f_dc_0");
    out_header.idx_f_rest_0 = find_property_index(out_header.properties, "f_rest_0");
    out_header.idx_scale_0 = find_property_index(out_header.properties, "scale_0");
    out_header.idx_rot_0 = find_property_index(out_header.properties, "rot_0");

    // 验证完整性
    bool complete = true;
    complete &= (out_header.idx_x >= 0);
    complete &= (out_header.idx_opacity >= 0);
    complete &= (out_header.idx_f_dc_0 >= 0);
    complete &= (out_header.idx_scale_0 >= 0);
    complete &= (out_header.idx_rot_0 >= 0);

    // 验证 f_rest 存在（可选：低阶 SH 模型可能没有 f_rest）
    if (out_header.idx_f_rest_0 >= 0) {
        // 验证 f_rest_0 ~ f_rest_44 连续存在
        for (int i = 0; i < 45; ++i) {
            char name[32];
            snprintf(name, sizeof(name), "f_rest_%d", i);
            if (find_property_index(out_header.properties, name) < 0) {
                complete = false;
                break;
            }
        }
    }

    // 验证 rot_0~3 和 scale_0~2
    for (int i = 0; i < 4; ++i) {
        char name[32];
        snprintf(name, sizeof(name), "rot_%d", i);
        complete &= (find_property_index(out_header.properties, name) >= 0);
    }
    for (int i = 0; i < 3; ++i) {
        char name[32];
        snprintf(name, sizeof(name), "scale_%d", i);
        complete &= (find_property_index(out_header.properties, name) >= 0);
    }

    out_header.has_all_3dgs_properties = complete;
    if (!complete) return -5;

    return 0;
}

// ============================================================================
// ingest_ply
// ============================================================================

int ingest_ply(const std::string& filepath, GaussianScene& out_scene) {
    // Step 0: 初始化
    out_scene = {};

    // Step 1: 解析头部
    PlyHeader header;
    int rc = parse_ply_header(filepath, header);
    if (rc != 0) return rc;

    // Step 2: 打开文件并获取大小
    int fd = open(filepath.c_str(), O_RDONLY);
    if (fd < 0) return -1;

    struct stat st;
    if (fstat(fd, &st) != 0) {
        close(fd);
        return -10;
    }
    size_t file_size = static_cast<size_t>(st.st_size);

    // 验证文件大小一致性
    size_t expected_data_size =
        header.header_size_bytes +
        header.vertex_count * header.vertex_stride_bytes;

    if (file_size < expected_data_size) {
        close(fd);
        return -12;
    }

    // Step 3: mmap 映射整个文件
    void* mapped = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);  // mmap 后 fd 可立即关闭

    if (mapped == MAP_FAILED) {
        return -10;
    }

    // 提示操作系统进行顺序预读
    madvise(mapped, file_size, MADV_SEQUENTIAL);

    // Step 4: 分配 Hot/Cold 内存池
    size_t N = header.vertex_count;

    GaussianHotPayload* hot = allocate_hot_payload(N);
    if (!hot) {
        munmap(mapped, file_size);
        return -11;
    }

    GaussianColdPayload* cold = allocate_cold_payload(N);
    if (!cold) {
        free(hot);
        munmap(mapped, file_size);
        return -11;
    }

    // Step 5: 一次全表遍历——数据转换与填充
    const uint8_t* data_start =
        static_cast<const uint8_t*>(mapped) + header.header_size_bytes;

    // 属性索引快捷引用
    const int px = header.idx_x;          // x
    // y = px + 1, z = px + 2
    const int p_opa = header.idx_opacity;
    const int p_dc = header.idx_f_dc_0;   // f_dc_0
    const int p_rest = header.idx_f_rest_0; // f_rest_0 (可能为 -1)
    const int p_sc = header.idx_scale_0;   // scale_0
    const int p_rot = header.idx_rot_0;    // rot_0

    const size_t stride = header.vertex_stride_bytes;

    // 统计量初始化
    float opa_min = std::numeric_limits<float>::max();
    float opa_max = std::numeric_limits<float>::lowest();
    double opa_sum = 0.0;

    float sc_min = std::numeric_limits<float>::max();
    float sc_max = std::numeric_limits<float>::lowest();

    float bbox_min[3] = {
        std::numeric_limits<float>::max(),
        std::numeric_limits<float>::max(),
        std::numeric_limits<float>::max()
    };
    float bbox_max[3] = {
        std::numeric_limits<float>::lowest(),
        std::numeric_limits<float>::lowest(),
        std::numeric_limits<float>::lowest()
    };

    for (size_t i = 0; i < N; ++i) {
        const float* vertex =
            reinterpret_cast<const float*>(data_start + i * stride);

        GaussianHotPayload& hp = hot[i];

        // ── position ──
        hp.position[0] = vertex[px];
        hp.position[1] = vertex[px + 1];
        hp.position[2] = vertex[px + 2];

        // 更新 BBox
        for (int d = 0; d < 3; ++d) {
            bbox_min[d] = std::min(bbox_min[d], hp.position[d]);
            bbox_max[d] = std::max(bbox_max[d], hp.position[d]);
        }

        // ── opacity（sigmoid 激活）──
        float raw_opa = vertex[p_opa];
        hp.opacity = sigmoid(raw_opa);
        opa_min = std::min(opa_min, hp.opacity);
        opa_max = std::max(opa_max, hp.opacity);
        opa_sum += static_cast<double>(hp.opacity);

        // ── covariance 3D ──
        // 从 PLY 读取四元数 (w, x, y, z) 和对数缩放
        float rot_w = vertex[p_rot];       // rot_0 = w
        float rot_x = vertex[p_rot + 1];   // rot_1 = x
        float rot_y = vertex[p_rot + 2];   // rot_2 = y
        float rot_z = vertex[p_rot + 3];   // rot_3 = z

        float log_sx = vertex[p_sc];       // scale_0
        float log_sy = vertex[p_sc + 1];   // scale_1
        float log_sz = vertex[p_sc + 2];   // scale_2

        // 更新缩放统计
        float sx = std::exp(log_sx);
        float sy = std::exp(log_sy);
        float sz = std::exp(log_sz);
        sc_min = std::min({sc_min, sx, sy, sz});
        sc_max = std::max({sc_max, sx, sy, sz});

        // 计算协方差上三角 → cov3d_col1, cov3d_col2
        float cov6[6];
        quat_scale_to_cov3d(rot_w, rot_x, rot_y, rot_z,
                            log_sx, log_sy, log_sz,
                            cov6);

        hp.cov3d_col1[0] = cov6[0];  // Σ00
        hp.cov3d_col1[1] = cov6[1];  // Σ01
        hp.cov3d_col1[2] = cov6[2];  // Σ02
        hp.cov3d_col2[0] = cov6[3];  // Σ11
        hp.cov3d_col2[1] = cov6[4];  // Σ12
        hp.cov3d_col2[2] = cov6[5];  // Σ22

        // ── base_color（SH DC → 初始视角无关色）──
        float f_dc_r = vertex[p_dc];
        float f_dc_g = vertex[p_dc + 1];
        float f_dc_b = vertex[p_dc + 2];
        sh_dc_to_base_color(f_dc_r, f_dc_g, f_dc_b, hp.base_color);

        // ── GPU 输出字段零初始化（已由 allocate_hot_payload memset 0 完成）──
        // hp.conic, hp.mean2d, hp.radius, hp.depth 已为 0

        // ── ColdPayload: SH 高阶系数 ──
        if (p_rest >= 0) {
            for (int k = 0; k < 45; ++k) {
                cold[i].sh_rest[k] = vertex[p_rest + k];
            }
        }
        // 若无高阶 SH（p_rest < 0），cold 已零初始化
    }

    // Step 6: munmap 释放映射
    munmap(mapped, file_size);

    // Step 7: 填充输出结构
    out_scene.hot_payloads = hot;
    out_scene.cold_payloads = cold;
    out_scene.count = N;

    out_scene.opacity_min = opa_min;
    out_scene.opacity_max = opa_max;
    out_scene.opacity_mean = (N > 0) ? static_cast<float>(opa_sum / N) : 0.0f;
    out_scene.scale_min = sc_min;
    out_scene.scale_max = sc_max;

    for (int d = 0; d < 3; ++d) {
        out_scene.position_bbox_min[d] = bbox_min[d];
        out_scene.position_bbox_max[d] = bbox_max[d];
    }

    return 0;
}

// ============================================================================
// free_scene
// ============================================================================

void free_scene(GaussianScene& scene) {
    if (scene.hot_payloads) {
        free(scene.hot_payloads);
        scene.hot_payloads = nullptr;
    }
    if (scene.cold_payloads) {
        free(scene.cold_payloads);
        scene.cold_payloads = nullptr;
    }
    scene.count = 0;
}

// ============================================================================
// print_ply_header
// ============================================================================

void print_ply_header(const PlyHeader& header) {
    printf("=== PLY 头部解析结果 ===\n");
    printf("  顶点数量:           %zu\n", header.vertex_count);
    printf("  头部大小:           %zu bytes\n", header.header_size_bytes);
    printf("  属性数量:           %zu\n", header.properties_per_vertex);
    printf("  顶点步长:           %zu bytes\n", header.vertex_stride_bytes);
    printf("  binary_little_endian: %s\n",
           header.is_binary_little_endian ? "是" : "否");
    printf("  完整 3DGS 属性:     %s\n",
           header.has_all_3dgs_properties ? "是" : "否");
    printf("  属性索引:\n");
    printf("    x:        %d\n", header.idx_x);
    printf("    opacity:  %d\n", header.idx_opacity);
    printf("    f_dc_0:   %d\n", header.idx_f_dc_0);
    printf("    f_rest_0: %d\n", header.idx_f_rest_0);
    printf("    scale_0:  %d\n", header.idx_scale_0);
    printf("    rot_0:    %d\n", header.idx_rot_0);
    printf("========================\n");
}

// ============================================================================
// print_scene_stats
// ============================================================================

void print_scene_stats(const GaussianScene& scene) {
    printf("=== 场景摄入统计 ===\n");
    printf("  图元数量:   %zu\n", scene.count);
    printf("  内存使用:\n");
    printf("    Hot 内存池:  %.2f MB  (%zu × %zu bytes)\n",
           scene.count * sizeof(GaussianHotPayload) / (1024.0 * 1024.0),
           scene.count, sizeof(GaussianHotPayload));
    printf("    Cold 内存池: %.2f MB  (%zu × %zu bytes)\n",
           scene.count * sizeof(GaussianColdPayload) / (1024.0 * 1024.0),
           scene.count, sizeof(GaussianColdPayload));
    printf("    总计:        %.2f MB\n",
           scene.count * (sizeof(GaussianHotPayload) + sizeof(GaussianColdPayload))
           / (1024.0 * 1024.0));
    printf("  Opacity 范围: [%.4f, %.4f], 均值: %.4f\n",
           scene.opacity_min, scene.opacity_max, scene.opacity_mean);
    printf("  Scale 范围:   [%.6f, %.6f] (exp 后)\n",
           scene.scale_min, scene.scale_max);
    printf("  BBox:\n");
    printf("    min: (%.4f, %.4f, %.4f)\n",
           scene.position_bbox_min[0],
           scene.position_bbox_min[1],
           scene.position_bbox_min[2]);
    printf("    max: (%.4f, %.4f, %.4f)\n",
           scene.position_bbox_max[0],
           scene.position_bbox_max[1],
           scene.position_bbox_max[2]);
    printf("    size: (%.4f, %.4f, %.4f)\n",
           scene.position_bbox_max[0] - scene.position_bbox_min[0],
           scene.position_bbox_max[1] - scene.position_bbox_min[1],
           scene.position_bbox_max[2] - scene.position_bbox_min[2]);
    printf("  128B 对齐验证: %s\n",
           verify_alignment(scene.hot_payloads, scene.count) ? "通过" : "失败");
    printf("=====================\n");
}

}  // namespace mslgs
