# ===========================================================================
# MSL-GS 顶层 CMake 构建脚本
# ===========================================================================
#
# 构建方式：
#   mkdir build && cd build
#   cmake .. -DCMAKE_BUILD_TYPE=Release
#   make -j$(sysctl -n hw.ncpu)
#   ctest --output-on-failure
#
# ===========================================================================

cmake_minimum_required(VERSION 3.26)
project(MSL-GS
    VERSION 0.1.0
    DESCRIPTION "Apple Silicon Native 3DGS 渲染引擎"
    LANGUAGES CXX OBJCXX
)

# ---------------------------------------------------------------------------
# 全局编译选项
# ---------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Apple Silicon 优化选项
if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64" AND APPLE)
    message(STATUS "[MSL-GS] 检测到 Apple Silicon (arm64)，启用原生优化")
    add_compile_options(-mcpu=apple-m1 -O2)
    # 128-byte 缓存行对齐（与 platform.h 中的 MSLGS_CACHE_LINE_SIZE 一致）
    add_compile_definitions(MSLGS_CACHE_LINE_SIZE=128)
endif()

# ---------------------------------------------------------------------------
# 引擎静态库
# ---------------------------------------------------------------------------
add_library(mslgs_engine STATIC
    engine/src/platform.cpp
    engine/src/ply_reader.cpp
    engine/src/culling.cpp
    engine/src/sh_eval.cpp
    engine/src/metal_context.mm
    engine/src/gpu_projection.mm
    engine/src/gpu_sorter.mm
    engine/src/renderer.mm
)

# Objective-C++ 编译选项（仅 .mm 文件自动启用 ARC）
set_source_files_properties(engine/src/metal_context.mm PROPERTIES
    COMPILE_FLAGS "-fobjc-arc"
)
set_source_files_properties(engine/src/gpu_projection.mm PROPERTIES
    COMPILE_FLAGS "-fobjc-arc"
)
set_source_files_properties(engine/src/gpu_sorter.mm PROPERTIES
    COMPILE_FLAGS "-fobjc-arc"
)
set_source_files_properties(engine/src/renderer.mm PROPERTIES
    COMPILE_FLAGS "-fobjc-arc"
)

target_include_directories(mslgs_engine PUBLIC
    engine/include
)

# macOS 框架链接（Foundation + Metal + MetalKit）
if(APPLE)
    target_link_libraries(mslgs_engine PUBLIC
        "-framework Foundation"
        "-framework Metal"
        "-framework MetalKit"
    )
endif()

# ---------------------------------------------------------------------------
# 测试配置
# ---------------------------------------------------------------------------
enable_testing()
add_subdirectory(tests/cpp)

# ---------------------------------------------------------------------------
# 实时交互视窗 (Step 7.1)
# ---------------------------------------------------------------------------
if(APPLE)
    add_executable(mslgs_viewer
        app/viewer/main.mm
    )
    set_source_files_properties(app/viewer/main.mm PROPERTIES
        COMPILE_FLAGS "-fobjc-arc"
    )
    target_include_directories(mslgs_viewer PRIVATE engine/include)
    target_link_libraries(mslgs_viewer PRIVATE
        mslgs_engine
        "-framework AppKit"
        "-framework Metal"
        "-framework MetalKit"
        "-framework QuartzCore"
    )
    # Shader 目录宏 — 供 viewer 定位 .metal 文件
    target_compile_definitions(mslgs_viewer PRIVATE
        MSLGS_VIEWER_SHADER_DIR="${CMAKE_SOURCE_DIR}/shaders"
    )
endif()
