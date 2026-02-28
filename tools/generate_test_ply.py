#!/usr/bin/env python3
"""
generate_test_ply.py — 生成标准 3DGS 格式的合成测试 PLY 文件

用途:
  为 MSL-GS 的 PLY mmap 摄入器和协方差数学验证提供测试数据。
  生成的 PLY 文件遵循 Metal-GS/minGS 的 save_ply 格式规范：
    62 个 float32 属性 × N 个顶点, binary_little_endian

  同时输出一个 JSON 参考文件（ground truth），包含：
    - 所有原始参数
    - 预计算的协方差矩阵上三角（用 numpy 验证）
    - sigmoid(opacity) 的期望值

使用方法:
  python tools/generate_test_ply.py [--count N] [--output PATH]
  默认输出: assets/test_gaussians.ply 和 assets/test_gaussians_truth.json

作者: MSL-GS 引擎团队
日期: 2026-02-28
"""

import argparse
import json
import struct
import os
import sys
import numpy as np
from pathlib import Path


# ============================================================================
# 3DGS PLY 属性名列表（62 个属性）
# ============================================================================

def get_3dgs_property_names():
    """返回标准 3DGS PLY 的 62 个属性名（按顺序）"""
    props = ["x", "y", "z", "nx", "ny", "nz"]
    props += [f"f_dc_{i}" for i in range(3)]
    props += [f"f_rest_{i}" for i in range(45)]
    props += ["opacity"]
    props += [f"scale_{i}" for i in range(3)]
    props += [f"rot_{i}" for i in range(4)]
    assert len(props) == 62
    return props


# ============================================================================
# 协方差矩阵计算（numpy 参考实现）
# ============================================================================

def quat_to_rotmat(q):
    """四元数 (w, x, y, z) → 3×3 旋转矩阵
    
    与 Metal-GS preprocess.metal::quat_to_rotmat() 数学等价。
    """
    q = q / np.linalg.norm(q)
    w, x, y, z = q

    R = np.array([
        [1 - 2*(y*y + z*z),  2*(x*y - w*z),      2*(x*z + w*y)],
        [2*(x*y + w*z),      1 - 2*(x*x + z*z),  2*(y*z - w*x)],
        [2*(x*z - w*y),      2*(y*z + w*x),      1 - 2*(x*x + y*y)]
    ], dtype=np.float32)
    return R


def compute_cov3d(quat, log_scale):
    """从四元数和对数缩放计算 3D 协方差矩阵上三角
    
    返回 6 元素: [Σ00, Σ01, Σ02, Σ11, Σ12, Σ22]
    """
    R = quat_to_rotmat(quat)
    s = np.exp(log_scale).astype(np.float32)
    
    # M = R · diag(s)
    M = R * s[np.newaxis, :]  # 广播: 每列乘以对应缩放
    
    # Σ = M · M^T
    Sigma = M @ M.T
    
    # 上三角 6 元素
    return np.array([
        Sigma[0, 0], Sigma[0, 1], Sigma[0, 2],
        Sigma[1, 1], Sigma[1, 2], Sigma[2, 2]
    ], dtype=np.float32)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


SH_C0 = 0.28209479177387814


# ============================================================================
# 测试高斯生成
# ============================================================================

def generate_test_gaussians(count: int, seed: int = 42):
    """生成带有已知参数的测试高斯
    
    前 5 个高斯使用精心选择的参数（用于精确数学验证）：
      #0: 单位四元数 (1,0,0,0), 均匀缩放
      #1: 90° X轴旋转, 非均匀缩放
      #2: 45° Y轴旋转, 大缩放差异
      #3: 180° Z轴旋转, 微小缩放
      #4: 任意旋转, 任意缩放
    
    其余使用随机参数生成。
    """
    rng = np.random.RandomState(seed)
    
    gaussians = []
    
    # ── 手工设计的精确验证用例 ──
    
    # #0: 单位旋转 + 均匀缩放
    gaussians.append({
        'position': np.array([1.0, 2.0, 3.0], dtype=np.float32),
        'normal': np.zeros(3, dtype=np.float32),
        'f_dc': np.array([0.5, 0.3, -0.2], dtype=np.float32),
        'f_rest': np.zeros(45, dtype=np.float32),
        'opacity_raw': 0.0,  # sigmoid(0) = 0.5
        'log_scale': np.array([0.0, 0.0, 0.0], dtype=np.float32),  # scale = [1,1,1]
        'quat': np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),  # identity
    })
    
    # #1: 90° X轴旋转 + 非均匀缩放
    # quat for 90° around X: (cos(45°), sin(45°), 0, 0) = (√2/2, √2/2, 0, 0)
    c = np.float32(np.cos(np.pi / 4))
    s = np.float32(np.sin(np.pi / 4))
    gaussians.append({
        'position': np.array([-1.0, 0.5, 2.0], dtype=np.float32),
        'normal': np.zeros(3, dtype=np.float32),
        'f_dc': np.array([1.0, -0.5, 0.8], dtype=np.float32),
        'f_rest': np.zeros(45, dtype=np.float32),
        'opacity_raw': 2.0,  # sigmoid(2) ≈ 0.8808
        'log_scale': np.log(np.array([2.0, 0.5, 1.0], dtype=np.float64)).astype(np.float32),
        'quat': np.array([c, s, 0.0, 0.0], dtype=np.float32),
    })
    
    # #2: 45° Y轴旋转 + 大缩放差异
    c45 = np.float32(np.cos(np.pi / 8))
    s45 = np.float32(np.sin(np.pi / 8))
    gaussians.append({
        'position': np.array([5.0, -3.0, 0.0], dtype=np.float32),
        'normal': np.zeros(3, dtype=np.float32),
        'f_dc': np.array([-1.0, 2.0, 0.0], dtype=np.float32),
        'f_rest': rng.randn(45).astype(np.float32) * 0.01,  # 小噪声
        'opacity_raw': -3.0,  # sigmoid(-3) ≈ 0.0474
        'log_scale': np.log(np.array([10.0, 0.1, 1.0], dtype=np.float64)).astype(np.float32),
        'quat': np.array([c45, 0.0, s45, 0.0], dtype=np.float32),
    })
    
    # #3: 180° Z轴旋转 + 微小缩放
    gaussians.append({
        'position': np.array([0.0, 0.0, 0.0], dtype=np.float32),
        'normal': np.zeros(3, dtype=np.float32),
        'f_dc': np.array([0.0, 0.0, 0.0], dtype=np.float32),
        'f_rest': np.zeros(45, dtype=np.float32),
        'opacity_raw': 5.0,  # sigmoid(5) ≈ 0.9933
        'log_scale': np.log(np.array([0.01, 0.01, 0.01], dtype=np.float64)).astype(np.float32),
        'quat': np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),  # 180° around Z
    })
    
    # #4: 任意旋转 + 任意缩放
    gaussians.append({
        'position': np.array([10.0, -5.0, 3.14], dtype=np.float32),
        'normal': np.zeros(3, dtype=np.float32),
        'f_dc': np.array([0.7, -0.3, 0.1], dtype=np.float32),
        'f_rest': rng.randn(45).astype(np.float32) * 0.1,
        'opacity_raw': 1.5,
        'log_scale': np.array([-0.5, 0.3, 1.2], dtype=np.float32),
        'quat': np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32),  # 120° around (1,1,1)
    })
    
    # ── 随机高斯 ──
    for i in range(count - 5):
        q = rng.randn(4).astype(np.float32)
        q = q / np.linalg.norm(q)  # 归一化
        
        gaussians.append({
            'position': rng.randn(3).astype(np.float32) * 5.0,
            'normal': np.zeros(3, dtype=np.float32),
            'f_dc': rng.randn(3).astype(np.float32),
            'f_rest': rng.randn(45).astype(np.float32) * 0.1,
            'opacity_raw': rng.randn(1).astype(np.float32).item() * 2.0,
            'log_scale': rng.randn(3).astype(np.float32) * 1.5 - 2.0,
            'quat': q,
        })
    
    return gaussians


# ============================================================================
# 写入 PLY 二进制文件
# ============================================================================

def write_ply(filepath: str, gaussians: list):
    """写入标准 3DGS binary_little_endian PLY 文件"""
    prop_names = get_3dgs_property_names()
    N = len(gaussians)
    
    # 构建头部
    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {N}",
    ]
    for name in prop_names:
        header_lines.append(f"property float {name}")
    header_lines.append("end_header")
    
    header_str = "\n".join(header_lines) + "\n"
    header_bytes = header_str.encode("ascii")
    
    with open(filepath, "wb") as f:
        f.write(header_bytes)
        
        for g in gaussians:
            # 按属性顺序打包 62 个 float32
            values = []
            values.extend(g['position'].tolist())      # x, y, z
            values.extend(g['normal'].tolist())         # nx, ny, nz
            values.extend(g['f_dc'].tolist())           # f_dc_0, f_dc_1, f_dc_2
            values.extend(g['f_rest'].tolist())         # f_rest_0 ~ f_rest_44
            values.append(g['opacity_raw'])             # opacity
            values.extend(g['log_scale'].tolist())      # scale_0, scale_1, scale_2
            values.extend(g['quat'].tolist())           # rot_0, rot_1, rot_2, rot_3
            
            assert len(values) == 62, f"Expected 62 values, got {len(values)}"
            f.write(struct.pack(f"<{len(values)}f", *values))
    
    file_size = os.path.getsize(filepath)
    expected_size = len(header_bytes) + N * 62 * 4
    assert file_size == expected_size, \
        f"File size mismatch: {file_size} != {expected_size}"
    
    print(f"[OK] PLY 写入成功: {filepath}")
    print(f"     顶点数: {N}, 文件大小: {file_size} bytes")
    print(f"     头部: {len(header_bytes)} bytes, 数据: {N * 62 * 4} bytes")


# ============================================================================
# 生成 Ground Truth JSON
# ============================================================================

def generate_truth(gaussians: list):
    """计算所有高斯的 ground truth（用于 C++ 测试断言）"""
    truths = []
    
    for i, g in enumerate(gaussians):
        # 协方差
        cov6 = compute_cov3d(g['quat'], g['log_scale'])
        
        # opacity
        opa = sigmoid(g['opacity_raw'])
        
        # base_color
        bc = SH_C0 * g['f_dc'] + 0.5
        
        truths.append({
            'index': i,
            'position': g['position'].tolist(),
            'opacity_raw': float(g['opacity_raw']),
            'opacity_activated': float(opa),
            'log_scale': g['log_scale'].tolist(),
            'scale_activated': np.exp(g['log_scale']).tolist(),
            'quat': g['quat'].tolist(),
            'cov3d_upper_triangle': cov6.tolist(),
            'cov3d_col1': cov6[:3].tolist(),
            'cov3d_col2': cov6[3:].tolist(),
            'f_dc': g['f_dc'].tolist(),
            'base_color': bc.tolist(),
            'f_rest_first5': g['f_rest'][:5].tolist(),
        })
    
    return truths


# ============================================================================
# main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="生成标准 3DGS 格式的合成测试 PLY 文件")
    parser.add_argument("--count", type=int, default=1000,
                        help="高斯图元数量 (默认: 1000)")
    parser.add_argument("--output", type=str, default=None,
                        help="输出 PLY 路径 (默认: assets/test_gaussians.ply)")
    parser.add_argument("--seed", type=int, default=42,
                        help="随机种子 (默认: 42)")
    args = parser.parse_args()
    
    # 确定输出路径
    script_dir = Path(__file__).parent.parent
    if args.output:
        ply_path = args.output
    else:
        assets_dir = script_dir / "assets"
        assets_dir.mkdir(exist_ok=True)
        ply_path = str(assets_dir / "test_gaussians.ply")
    
    truth_path = ply_path.replace(".ply", "_truth.json")
    
    count = max(args.count, 5)  # 至少 5 个（手工用例）
    
    print(f"=== 生成合成测试 PLY ===")
    print(f"  数量: {count}")
    print(f"  种子: {args.seed}")
    print(f"  输出: {ply_path}")
    
    # 生成高斯
    gaussians = generate_test_gaussians(count, seed=args.seed)
    
    # 写入 PLY
    write_ply(ply_path, gaussians)
    
    # 生成 Ground Truth
    truths = generate_truth(gaussians)
    
    with open(truth_path, "w") as f:
        json.dump({
            'count': count,
            'seed': args.seed,
            'properties_per_vertex': 62,
            'format': 'binary_little_endian',
            'gaussians': truths
        }, f, indent=2)
    
    print(f"[OK] Ground Truth 写入: {truth_path}")
    
    # 验证前 5 个高斯的协方差
    print(f"\n=== 前 5 个高斯的协方差验证数据 ===")
    for i in range(5):
        t = truths[i]
        print(f"  #{i}: quat={t['quat']}")
        print(f"       scale={t['scale_activated']}")
        print(f"       cov3d={t['cov3d_upper_triangle']}")
        print(f"       opacity={t['opacity_activated']:.6f}")
        print(f"       base_color={t['base_color']}")
    
    print(f"\n=== 完成 ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
