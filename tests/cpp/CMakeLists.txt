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
