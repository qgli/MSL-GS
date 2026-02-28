#!/usr/bin/env python3
"""
verify_cache_line.py — 硬件缓存行检测工具

通过 macOS sysctl 接口查询 Apple Silicon 的缓存行大小、CPU 拓扑、
内存配置等关键硬件参数，输出 MSL-GS 引擎所需的硬件基准报告。

用法：
    python tools/verify_cache_line.py

依赖：无（仅使用 Python 标准库 + macOS ctypes 绑定）
"""

import ctypes
import ctypes.util
import struct
import platform
import os
import sys


def sysctl_by_name(name: str) -> int | None:
    """通过 macOS sysctlbyname 查询整数型硬件参数"""
    libc = ctypes.CDLL(ctypes.util.find_library("c"))
    
    buf = ctypes.c_uint64(0)
    buf_len = ctypes.c_size_t(ctypes.sizeof(buf))
    
    ret = libc.sysctlbyname(
        name.encode("utf-8"),
        ctypes.byref(buf),
        ctypes.byref(buf_len),
        None,
        ctypes.c_size_t(0),
    )
    
    if ret != 0:
        return None
    
    # 根据实际返回的字节数选择解码方式
    if buf_len.value == 4:
        return ctypes.c_uint32.from_buffer_copy(
            struct.pack("Q", buf.value)[:4]
        ).value
    return buf.value


def main():
    print("=" * 60)
    print("  MSL-GS 硬件缓存行检测工具")
    print("=" * 60)
    print()
    
    # 基础信息
    print(f"  Python:        {sys.version.split()[0]}")
    print(f"  平台:          {platform.platform()}")
    print(f"  处理器:        {platform.processor()}")
    print(f"  架构:          {platform.machine()}")
    print()
    
    # sysctl 查询
    queries = [
        ("hw.cachelinesize",          "缓存行大小 (Bytes)"),
        ("hw.l1dcachesize",            "L1 数据缓存 (Bytes)"),
        ("hw.l1icachesize",            "L1 指令缓存 (Bytes)"),
        ("hw.l2cachesize",             "L2 缓存 (Bytes)"),
        ("hw.physicalcpu",             "物理 CPU 核心数"),
        ("hw.logicalcpu",              "逻辑 CPU 核心数"),
        ("hw.perflevel0.physicalcpu",  "P-Core 数量 (Firestorm)"),
        ("hw.perflevel1.physicalcpu",  "E-Core 数量 (Icestorm)"),
        ("hw.memsize",                 "物理内存总量 (Bytes)"),
        ("hw.pagesize",                "页面大小 (Bytes)"),
        ("machdep.cpu.brand_string",    "CPU 品牌"),
    ]
    
    print("  ─── sysctl 硬件参数 ───")
    cache_line = None
    for key, desc in queries:
        val = sysctl_by_name(key)
        if val is not None:
            if "memsize" in key or "cachesize" in key:
                if val > 1024 * 1024:
                    print(f"  {desc:30s} = {val:>12,} ({val // (1024*1024)} MB)")
                else:
                    print(f"  {desc:30s} = {val:>12,} ({val // 1024} KB)")
            else:
                print(f"  {desc:30s} = {val:>12,}")
            if key == "hw.cachelinesize":
                cache_line = val
        else:
            print(f"  {desc:30s} = {'(不可用)':>12s}")
    
    print()
    
    # MSL-GS 对齐验证
    expected = 128
    print("  ─── MSL-GS 对齐验证 ───")
    if cache_line is not None:
        if cache_line == expected:
            print(f"  ✓ 硬件缓存行 ({cache_line}B) == MSL-GS 编译期假设 ({expected}B)")
            print(f"  ✓ GaussianHotPayload 的 alignas({expected}) 完美匹配硬件")
        else:
            print(f"  ✗ 硬件缓存行 ({cache_line}B) != MSL-GS 编译期假设 ({expected}B)")
            print(f"    建议: 以 -DMSLGS_CACHE_LINE_SIZE={cache_line} 重新编译 C++ 引擎")
    else:
        print(f"  ? 无法查询硬件缓存行大小，将使用默认值 {expected}B")
    
    # 内存预算评估
    print()
    print("  ─── 内存预算评估 ───")
    mem = sysctl_by_name("hw.memsize")
    if mem:
        mem_gb = mem / (1024**3)
        for n_gauss in [100_000, 500_000, 1_000_000, 5_000_000]:
            hot_mb = n_gauss * 128 / (1024**2)
            cold_mb = n_gauss * 180 / (1024**2)
            total_mb = hot_mb + cold_mb
            pct = total_mb / (mem_gb * 1024) * 100
            print(f"  {n_gauss:>10,} 图元: Hot={hot_mb:7.1f}MB + Cold={cold_mb:7.1f}MB"
                  f" = {total_mb:7.1f}MB ({pct:.1f}% of {mem_gb:.0f}GB)")
    
    print()
    print("=" * 60)


if __name__ == "__main__":
    main()
