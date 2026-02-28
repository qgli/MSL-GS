# ===========================================================================
# MSL-GS C++ 测试套件
# ===========================================================================

# ---------------------------------------------------------------------------
# test_alignment — 128-Byte 缓存行对齐验证
# ---------------------------------------------------------------------------
add_executable(test_alignment test_alignment.cpp)
target_link_libraries(test_alignment PRIVATE mslgs_engine)
add_test(NAME alignment_verification COMMAND test_alignment)

# ---------------------------------------------------------------------------
# test_platform — 平台检测与硬件查询验证
# ---------------------------------------------------------------------------
add_executable(test_platform test_platform.cpp)
target_link_libraries(test_platform PRIVATE mslgs_engine)
add_test(NAME platform_detection COMMAND test_platform)

# ---------------------------------------------------------------------------
# test_covariance — 协方差矩阵数学验证
# ---------------------------------------------------------------------------
add_executable(test_covariance test_covariance.cpp)
target_link_libraries(test_covariance PRIVATE mslgs_engine)
add_test(NAME covariance_math COMMAND test_covariance)

# ---------------------------------------------------------------------------
# test_ply_reader — PLY mmap 摄入器端到端验证
# ---------------------------------------------------------------------------
add_executable(test_ply_reader test_ply_reader.cpp)
target_link_libraries(test_ply_reader PRIVATE mslgs_engine)
add_test(NAME ply_reader_e2e COMMAND test_ply_reader)

# ---------------------------------------------------------------------------
# test_metal_context — Metal UMA 共享内存桥接验证
# ---------------------------------------------------------------------------
add_executable(test_metal_context test_metal_context.cpp)
target_link_libraries(test_metal_context PRIVATE mslgs_engine)
add_test(NAME metal_context_uma COMMAND test_metal_context)

# ---------------------------------------------------------------------------
# test_cpu_pipeline — CPU 预处理管线 (Culling + SH) 端到端验证
# ---------------------------------------------------------------------------
add_executable(test_cpu_pipeline test_cpu_pipeline.cpp)
target_link_libraries(test_cpu_pipeline PRIVATE mslgs_engine)
add_test(NAME cpu_pipeline_e2e COMMAND test_cpu_pipeline)

# ---------------------------------------------------------------------------
# test_gpu_projection — GPU 投影管线 + GCD 多核基准验证
# ---------------------------------------------------------------------------
add_executable(test_gpu_projection test_gpu_projection.cpp)
target_link_libraries(test_gpu_projection PRIVATE mslgs_engine)
target_compile_definitions(test_gpu_projection PRIVATE
    MSLGS_SHADER_DIR="${CMAKE_SOURCE_DIR}/shaders"
)
add_test(NAME gpu_projection_e2e COMMAND test_gpu_projection)

# ---------------------------------------------------------------------------
# test_gpu_sorter — GPU 排序管线 (分发 + 双调排序) 端到端验证
# ---------------------------------------------------------------------------
add_executable(test_gpu_sorter test_gpu_sorter.cpp)
target_link_libraries(test_gpu_sorter PRIVATE mslgs_engine)
target_compile_definitions(test_gpu_sorter PRIVATE
    MSLGS_SHADER_DIR="${CMAKE_SOURCE_DIR}/shaders"
)
add_test(NAME gpu_sorter_e2e COMMAND test_gpu_sorter)

# ---------------------------------------------------------------------------
# test_e2e_render — 同步光栅化 E2E 首屏渲染测试
# ---------------------------------------------------------------------------
add_executable(test_e2e_render test_e2e_render.cpp)
target_link_libraries(test_e2e_render PRIVATE mslgs_engine)
target_compile_definitions(test_e2e_render PRIVATE
    MSLGS_SHADER_DIR="${CMAKE_SOURCE_DIR}/shaders"
)
add_test(NAME e2e_render COMMAND test_e2e_render)

# ---------------------------------------------------------------------------
# test_async_benchmark — 1M 高斯异步双缓冲性能压测
# ---------------------------------------------------------------------------
add_executable(test_async_benchmark test_async_benchmark.cpp)
target_link_libraries(test_async_benchmark PRIVATE mslgs_engine)
target_compile_definitions(test_async_benchmark PRIVATE
    MSLGS_SHADER_DIR="${CMAKE_SOURCE_DIR}/shaders"
)
add_test(NAME async_benchmark COMMAND test_async_benchmark)
