/**
 * @file image_writer.h
 * @brief PPM P6 图像写入器 — Header-Only
 *
 * 将 RGBA8 像素数据写入 PPM P6 (二进制 RGB) 格式文件。
 * 用于 E2E 渲染测试的视觉验证输出。
 *
 * PPM P6 格式:
 *   "P6\n<width> <height>\n255\n" + width*height*3 字节 RGB 二进制数据
 *
 * 使用方法:
 *   #include "image_writer.h"
 *   mslgs::write_ppm("output.ppm", rgba_data.data(), 512, 512);
 */

#ifndef MSLGS_IMAGE_WRITER_H
#define MSLGS_IMAGE_WRITER_H

#include <cstdio>
#include <cstdint>

namespace mslgs {

/**
 * @brief 将 RGBA8 像素写入 PPM P6 文件
 *
 * @param path    输出文件路径
 * @param rgba    RGBA8 像素数据 (width * height * 4 bytes)
 * @param width   图像宽度
 * @param height  图像高度
 * @return true 写入成功, false 写入失败
 */
inline bool write_ppm(const char* path,
                      const uint8_t* rgba,
                      uint32_t width, uint32_t height)
{
    FILE* f = fopen(path, "wb");
    if (!f) return false;

    // PPM P6 头
    fprintf(f, "P6\n%u %u\n255\n", width, height);

    // 写入 RGB (跳过 Alpha 通道)
    for (uint32_t i = 0; i < width * height; ++i) {
        fputc(rgba[i * 4 + 0], f);   // R
        fputc(rgba[i * 4 + 1], f);   // G
        fputc(rgba[i * 4 + 2], f);   // B
    }

    fclose(f);
    return true;
}

}  // namespace mslgs

#endif  // MSLGS_IMAGE_WRITER_H
