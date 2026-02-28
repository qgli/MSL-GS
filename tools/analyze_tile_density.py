#!/usr/bin/env python3
"""
analyze_tile_density.py — Tile 密度预分析：前置量化最高危风险

用途:
  在编写 Metal Shader 之前，用纯 CPU 软件模拟 3DGS 图元的 2D 投影，
  统计以 16×16 为一个 Tile 时，每个 Tile 中命中的高斯图元数量分布。

  目标：
    - 找出最大值 (Max Gaussians per Tile)
    - 计算均值与各百分位数
    - 输出直方图
    - 决定片上双调排序的 K 值是否够用

  如果绝大多数 Tile 的图元数低于 1024，片上排序策略安全；
  如果存在大量 Tile 超过 1024，需要设计剔除或溢出回退机制。

使用方法:
  python tools/analyze_tile_density.py --ply PATH [--width W] [--height H]
  python tools/analyze_tile_density.py --synthetic N  (使用合成数据)

数学模型:
  给定摄像头参数 (内参 K, 外参 [R|t])，
  对每个 3DGS 图元:
    1. 将中心位置投影到屏幕: p_2d = K · (R · p_3d + t)
    2. 将 3D 协方差投影到 2D: Σ' = J·W·Σ·W^T·J^T
    3. 计算 3σ 包围盒半径 → 像素空间的椭圆/轴对齐包围盒
    4. 枚举包围盒覆盖的所有 16×16 Tile

作者: MSL-GS 引擎团队
日期: 2026-02-28
"""

import argparse
import json
import struct
import sys
import os
import time
import numpy as np
from pathlib import Path


# ============================================================================
# PLY 读取（轻量 Python 版本）
# ============================================================================

def read_ply_binary(filepath: str):
    """读取 binary_little_endian PLY，返回 (positions[N,3], scales[N,3], rots[N,4], opacities[N])"""
    with open(filepath, 'rb') as f:
        # 解析头部
        header_lines = []
        while True:
            line = f.readline().decode('ascii').strip()
            header_lines.append(line)
            if line == 'end_header':
                break

        # 提取顶点数和属性
        vertex_count = 0
        properties = []
        in_vertex = False
        for line in header_lines:
            if line.startswith('element vertex'):
                vertex_count = int(line.split()[-1])
                in_vertex = True
            elif line.startswith('element '):
                in_vertex = False
            elif in_vertex and line.startswith('property float'):
                properties.append(line.split()[-1])

        num_props = len(properties)
        header_size = f.tell()
        
        # 读取二进制数据
        data = np.frombuffer(
            f.read(vertex_count * num_props * 4),
            dtype=np.float32
        ).reshape(vertex_count, num_props)

    # 查找属性索引
    prop_idx = {p: i for i, p in enumerate(properties)}

    positions = np.stack([
        data[:, prop_idx['x']],
        data[:, prop_idx['y']],
        data[:, prop_idx['z']]
    ], axis=1)

    if 'scale_0' in prop_idx:
        scales = np.stack([
            data[:, prop_idx['scale_0']],
            data[:, prop_idx['scale_1']],
            data[:, prop_idx['scale_2']]
        ], axis=1)
    else:
        scales = np.zeros((vertex_count, 3), dtype=np.float32)

    if 'rot_0' in prop_idx:
        rots = np.stack([
            data[:, prop_idx['rot_0']],
            data[:, prop_idx['rot_1']],
            data[:, prop_idx['rot_2']],
            data[:, prop_idx['rot_3']]
        ], axis=1)
    else:
        rots = np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (vertex_count, 1))

    if 'opacity' in prop_idx:
        opacities = 1.0 / (1.0 + np.exp(-data[:, prop_idx['opacity']]))
    else:
        opacities = np.ones(vertex_count, dtype=np.float32) * 0.5

    print(f"[PLY] 读取完成: {vertex_count} 个高斯, {num_props} 个属性")
    return positions, scales, rots, opacities


def generate_synthetic_gaussians(count: int, seed: int = 42):
    """生成合成高斯数据（用于无 PLY 文件时的测试）"""
    rng = np.random.RandomState(seed)
    
    positions = rng.randn(count, 3).astype(np.float32) * 3.0
    
    # log-space scales: 大多数较小，少数很大
    scales = rng.randn(count, 3).astype(np.float32) * 1.5 - 2.0
    
    # 随机四元数
    rots = rng.randn(count, 4).astype(np.float32)
    rots /= np.linalg.norm(rots, axis=1, keepdims=True)
    
    opacities = np.clip(rng.rand(count).astype(np.float32), 0.01, 0.99)
    
    print(f"[合成] 生成 {count} 个随机高斯")
    return positions, scales, rots, opacities


# ============================================================================
# 3DGS 数学模拟
# ============================================================================

def quat_to_rotmat_batch(quats):
    """批量四元数 → 旋转矩阵 [N, 3, 3]"""
    quats = quats / np.linalg.norm(quats, axis=1, keepdims=True)
    w, x, y, z = quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]
    
    R = np.zeros((len(quats), 3, 3), dtype=np.float32)
    R[:, 0, 0] = 1 - 2*(y*y + z*z)
    R[:, 0, 1] = 2*(x*y - w*z)
    R[:, 0, 2] = 2*(x*z + w*y)
    R[:, 1, 0] = 2*(x*y + w*z)
    R[:, 1, 1] = 1 - 2*(x*x + z*z)
    R[:, 1, 2] = 2*(y*z - w*x)
    R[:, 2, 0] = 2*(x*z - w*y)
    R[:, 2, 1] = 2*(y*z + w*x)
    R[:, 2, 2] = 1 - 2*(x*x + y*y)
    return R


def compute_cov3d_batch(rots, log_scales):
    """批量计算 3D 协方差矩阵 [N, 3, 3]"""
    N = len(rots)
    R = quat_to_rotmat_batch(rots)
    S = np.exp(log_scales)  # [N, 3]
    
    # M = R · diag(S): 对 R 的每列乘以对应缩放
    M = R * S[:, np.newaxis, :]  # [N, 3, 3]
    
    # Σ = M · M^T
    cov3d = np.matmul(M, M.transpose(0, 2, 1))  # [N, 3, 3]
    return cov3d


def project_gaussians(positions, cov3d, view_matrix, proj_matrix, 
                      width, height, near=0.01):
    """
    将高斯图元投影到 2D 屏幕空间
    
    返回:
      mean2d: [N, 2] 屏幕坐标
      cov2d: [N, 2, 2] 投影后的 2D 协方差
      radii: [N] 像素空间的 3σ 半径
      valid: [N] bool 是否在视锥内
    """
    N = len(positions)
    
    # 变换到相机坐标系: p_cam = W · [p, 1]^T
    # view_matrix: [4, 4] (world → camera)
    ones = np.ones((N, 1), dtype=np.float32)
    p_homo = np.concatenate([positions, ones], axis=1)  # [N, 4]
    p_cam = (view_matrix @ p_homo.T).T  # [N, 4]
    
    # 提取相机空间坐标
    tx = p_cam[:, 0]
    ty = p_cam[:, 1]
    tz = p_cam[:, 2]
    
    # 深度剔除: z 必须为正 (在相机前方)
    valid = tz > near
    
    # 透视投影 Jacobian (简化版)
    fx = proj_matrix[0, 0] * width / 2.0
    fy = proj_matrix[1, 1] * height / 2.0
    
    # 安全除法
    tz_safe = np.where(valid, tz, 1.0)
    
    # NDC 坐标  
    ndc_x = tx / tz_safe
    ndc_y = ty / tz_safe
    
    # 屏幕坐标 (像素)
    mean2d = np.zeros((N, 2), dtype=np.float32)
    mean2d[:, 0] = fx * ndc_x + width / 2.0
    mean2d[:, 1] = fy * ndc_y + height / 2.0
    
    # 2D 协方差投影: Σ' = J · W_3x3 · Σ · W_3x3^T · J^T
    W = view_matrix[:3, :3]  # [3, 3]
    
    # 对每个高斯计算 Jacobian
    # J = [[fx/tz, 0, -fx*tx/tz²],
    #      [0, fy/tz, -fy*ty/tz²]]
    cov2d = np.zeros((N, 2, 2), dtype=np.float32)
    radii = np.zeros(N, dtype=np.float32)
    
    for i in range(N):
        if not valid[i]:
            continue
            
        z = tz_safe[i]
        z2 = z * z
        
        J = np.array([
            [fx / z, 0, -fx * tx[i] / z2],
            [0, fy / z, -fy * ty[i] / z2]
        ], dtype=np.float32)
        
        # T = J · W
        T = J @ W  # [2, 3]
        
        # Σ' = T · Σ · T^T
        sigma2d = T @ cov3d[i] @ T.T  # [2, 2]
        
        # 加入低通滤波（防止小高斯造成锯齿）
        sigma2d[0, 0] += 0.3
        sigma2d[1, 1] += 0.3
        
        cov2d[i] = sigma2d
        
        # 3σ 半径: 取特征值的最大者
        eigvals = np.linalg.eigvalsh(sigma2d)
        max_eigval = max(eigvals[0], eigvals[1], 0.0)
        radii[i] = np.ceil(3.0 * np.sqrt(max_eigval))
    
    return mean2d, cov2d, radii, valid


def compute_tile_density(mean2d, radii, valid, width, height, tile_size=16):
    """
    统计每个 Tile 中命中的高斯图元数量
    
    Returns:
      tile_counts: [tiles_y, tiles_x] 每个 Tile 的命中数
    """
    tiles_x = (width + tile_size - 1) // tile_size
    tiles_y = (height + tile_size - 1) // tile_size
    tile_counts = np.zeros((tiles_y, tiles_x), dtype=np.int32)
    
    N = len(mean2d)
    total_touches = 0
    
    for i in range(N):
        if not valid[i] or radii[i] <= 0:
            continue
        
        cx, cy = mean2d[i]
        r = radii[i]
        
        # 包围盒 (像素)
        x_min = max(0, int(cx - r))
        x_max = min(width - 1, int(cx + r))
        y_min = max(0, int(cy - r))
        y_max = min(height - 1, int(cy + r))
        
        if x_min > x_max or y_min > y_max:
            continue
        
        # 覆盖的 Tile 范围
        tile_x_min = x_min // tile_size
        tile_x_max = min(tiles_x - 1, x_max // tile_size)
        tile_y_min = y_min // tile_size
        tile_y_max = min(tiles_y - 1, y_max // tile_size)
        
        for ty in range(tile_y_min, tile_y_max + 1):
            for tx in range(tile_x_min, tile_x_max + 1):
                tile_counts[ty, tx] += 1
                total_touches += 1
    
    return tile_counts, total_touches


# ============================================================================
# 默认相机参数
# ============================================================================

def create_default_camera(positions, width, height, fov_deg=60.0):
    """
    根据场景 BBox 自动生成合理的相机参数
    
    策略: 将相机放在 BBox 中心的面前，距离为 BBox 对角线长度，朝向中心
    """
    bbox_min = positions.min(axis=0)
    bbox_max = positions.max(axis=0)
    center = (bbox_min + bbox_max) / 2.0
    extent = np.linalg.norm(bbox_max - bbox_min)
    
    # 将相机沿 -Z 方向后退
    camera_pos = center.copy()
    camera_pos[2] += extent * 1.5  # 距离场景中心 1.5 倍对角线
    
    # Look-at: 朝向场景中心
    # forward 指向 camera → scene 方向
    forward = center - camera_pos
    forward = forward / np.linalg.norm(forward)
    
    # 3DGS 惯例: 深度轴 = forward, 正值 = 在相机前方
    up_hint = np.array([0, 1, 0], dtype=np.float32)
    right = np.cross(forward, up_hint)
    if np.linalg.norm(right) < 1e-6:
        up_hint = np.array([1, 0, 0], dtype=np.float32)
        right = np.cross(forward, up_hint)
    right = right / np.linalg.norm(right)
    up = np.cross(right, forward)
    
    # View matrix (world → camera)
    # Camera space: x=right, y=up, z=forward (depth positive = in front)
    R = np.eye(4, dtype=np.float32)
    R[0, :3] = right
    R[1, :3] = up
    R[2, :3] = forward  # NOT -forward: depth must be positive for visible points
    
    T = np.eye(4, dtype=np.float32)
    T[:3, 3] = -camera_pos
    
    view_matrix = R @ T
    
    # Projection matrix (透视投影)
    fov = np.radians(fov_deg)
    aspect = width / height
    near = 0.01
    far = extent * 10.0
    
    f = 1.0 / np.tan(fov / 2.0)
    proj = np.zeros((4, 4), dtype=np.float32)
    proj[0, 0] = f / aspect
    proj[1, 1] = f
    proj[2, 2] = -(far + near) / (far - near)
    proj[2, 3] = -2 * far * near / (far - near)
    proj[3, 2] = -1
    
    return view_matrix, proj, camera_pos, center, extent


# ============================================================================
# 分析报告
# ============================================================================

def print_analysis_report(tile_counts, total_touches, width, height, 
                          tile_size, N, N_valid, K_threshold=1024):
    """打印详细的 Tile 密度分析报告"""
    flat = tile_counts.flatten()
    nonzero = flat[flat > 0]
    
    print("\n" + "=" * 70)
    print("  MSL-GS Tile 密度分析报告")
    print("=" * 70)
    
    print(f"\n  场景参数:")
    print(f"    总高斯数:         {N:,}")
    print(f"    有效投影数:       {N_valid:,} ({N_valid/N*100:.1f}%)")
    print(f"    屏幕分辨率:       {width} × {height}")
    print(f"    Tile 大小:        {tile_size} × {tile_size}")
    print(f"    Tile 网格:        {tile_counts.shape[1]} × {tile_counts.shape[0]}")
    print(f"    总 Tile 数:       {flat.size:,}")
    print(f"    非空 Tile 数:     {len(nonzero):,} ({len(nonzero)/flat.size*100:.1f}%)")
    print(f"    总 Tile-图元交:   {total_touches:,}")
    
    print(f"\n  密度统计:")
    print(f"    最大值 (Max):     {flat.max():,}")
    print(f"    均值 (Mean):      {flat.mean():.1f}")
    print(f"    非空均值:         {nonzero.mean():.1f}" if len(nonzero) > 0 else "    非空均值: N/A")
    print(f"    中位数:           {np.median(flat):.0f}")
    
    if len(nonzero) > 0:
        percentiles = [50, 75, 90, 95, 99, 99.5, 99.9, 100]
        print(f"\n  非空 Tile 百分位数:")
        for p in percentiles:
            val = np.percentile(nonzero, p)
            print(f"    P{p:<5}: {val:>8.0f}")
    
    # K=1024 风险评估
    over_k = np.sum(flat > K_threshold)
    print(f"\n  ⚠️  风险评估 (K={K_threshold}):")
    print(f"    超过 K 的 Tile 数:  {over_k:,} ({over_k/flat.size*100:.3f}%)")
    
    if over_k == 0:
        print(f"    ✅ 安全: 所有 Tile 均在 K={K_threshold} 以内")
        print(f"       → 片上双调排序无需溢出回退机制")
    elif over_k / flat.size < 0.01:
        print(f"    ⚠️  边缘安全: 少量 Tile 超限 ({over_k}个)")
        print(f"       → 建议: 实现简单的 Spill-to-VRAM 回退路径")
        print(f"       → 或增大 K 值（需验证 Threadgroup Memory 容量）")
    else:
        pct = over_k / flat.size * 100
        print(f"    🚨 危险: {pct:.1f}% 的 Tile 超过 K={K_threshold}!")
        print(f"       → 必须实现: 前置视锥剔除 + 贡献度剔除")
        print(f"       → 必须实现: Spill-to-VRAM 回退路径")
        print(f"       → 考虑增大 K 至 2048 或 4096")
    
    # K 值建议
    max_val = flat.max()
    suggested_k = 256
    while suggested_k < max_val and suggested_k < 16384:
        suggested_k *= 2
    mem_usage = suggested_k * 8  # 8 bytes per key-value pair
    print(f"\n  建议 K 值:  {suggested_k}")
    print(f"  排序内存需求: {mem_usage} bytes ({mem_usage/1024:.1f} KB / 32 KB)")
    
    if mem_usage <= 32768:
        print(f"  ✅ 在 32KB Threadgroup Memory 容量内")
    else:
        print(f"  🚨 超出 32KB Threadgroup Memory！需要减小 K 或多轮排序")
    
    print("\n" + "=" * 70)
    
    return {
        'max': int(flat.max()),
        'mean': float(flat.mean()),
        'nonzero_mean': float(nonzero.mean()) if len(nonzero) > 0 else 0,
        'over_k': int(over_k),
        'suggested_k': int(suggested_k),
        'total_touches': int(total_touches),
    }


def save_histogram_text(tile_counts, output_path):
    """保存文本格式的直方图"""
    flat = tile_counts.flatten()
    nonzero = flat[flat > 0]
    
    if len(nonzero) == 0:
        return
    
    max_val = nonzero.max()
    bins = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]
    bins = [b for b in bins if b <= max_val * 2]
    if bins[-1] < max_val:
        bins.append(max_val + 1)
    
    hist, bin_edges = np.histogram(nonzero, bins=bins)
    
    with open(output_path, 'w') as f:
        f.write("MSL-GS Tile Density Histogram\n")
        f.write("=" * 60 + "\n")
        f.write(f"{'Range':<20} {'Count':<10} {'Percentage':<15} Bar\n")
        f.write("-" * 60 + "\n")
        
        max_count = hist.max() if hist.max() > 0 else 1
        for i in range(len(hist)):
            if hist[i] > 0:
                lo = int(bin_edges[i])
                hi = int(bin_edges[i+1]) - 1
                pct = hist[i] / len(nonzero) * 100
                bar_len = int(hist[i] / max_count * 40)
                bar = "█" * bar_len
                f.write(f"[{lo:>5} - {hi:>5}]  {hist[i]:<10,d} {pct:>6.2f}%        {bar}\n")
    
    print(f"[OK] 直方图已保存: {output_path}")


# ============================================================================
# main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="MSL-GS Tile 密度预分析工具")
    parser.add_argument("--ply", type=str, default=None,
                        help=".ply 文件路径")
    parser.add_argument("--synthetic", type=int, default=None,
                        help="使用合成数据 (指定数量)")
    parser.add_argument("--width", type=int, default=1920,
                        help="屏幕宽度 (默认: 1920)")
    parser.add_argument("--height", type=int, default=1080,
                        help="屏幕高度 (默认: 1080)")
    parser.add_argument("--tile-size", type=int, default=16,
                        help="Tile 大小 (默认: 16)")
    parser.add_argument("--fov", type=float, default=60.0,
                        help="视场角 (度, 默认: 60)")
    parser.add_argument("--K", type=int, default=1024,
                        help="Tile 容量阈值 (默认: 1024)")
    parser.add_argument("--output", type=str, default=None,
                        help="输出 JSON 报告路径")
    parser.add_argument("--seed", type=int, default=42,
                        help="合成数据随机种子")
    args = parser.parse_args()
    
    # 加载或生成数据
    if args.ply:
        positions, scales, rots, opacities = read_ply_binary(args.ply)
    elif args.synthetic:
        positions, scales, rots, opacities = generate_synthetic_gaussians(
            args.synthetic, seed=args.seed)
    else:
        # 默认使用项目内的测试 PLY
        default_ply = Path(__file__).parent.parent / "assets" / "test_gaussians.ply"
        if default_ply.exists():
            positions, scales, rots, opacities = read_ply_binary(str(default_ply))
        else:
            print("[INFO] 无 PLY 文件可用，使用 100,000 合成高斯")
            positions, scales, rots, opacities = generate_synthetic_gaussians(
                100000, seed=args.seed)
    
    N = len(positions)
    width, height = args.width, args.height
    tile_size = args.tile_size
    
    print(f"\n{'=' * 70}")
    print(f"  MSL-GS Tile 密度分析")
    print(f"{'=' * 70}")
    print(f"  高斯数量:    {N:,}")
    print(f"  分辨率:      {width} × {height}")
    print(f"  Tile 大小:   {tile_size} × {tile_size}")
    
    # Step 1: 计算 3D 协方差
    t0 = time.time()
    cov3d = compute_cov3d_batch(rots, scales)
    t_cov = time.time() - t0
    print(f"\n  3D 协方差计算: {t_cov:.3f}s")
    
    # Step 2: 生成相机参数
    view_matrix, proj_matrix, cam_pos, scene_center, scene_extent = \
        create_default_camera(positions, width, height, fov_deg=args.fov)
    
    print(f"  相机位置:    ({cam_pos[0]:.2f}, {cam_pos[1]:.2f}, {cam_pos[2]:.2f})")
    print(f"  场景中心:    ({scene_center[0]:.2f}, {scene_center[1]:.2f}, {scene_center[2]:.2f})")
    print(f"  场景范围:    {scene_extent:.2f}")
    
    # Step 3: 2D 投影
    t0 = time.time()
    mean2d, cov2d, radii, valid = project_gaussians(
        positions, cov3d, view_matrix, proj_matrix, width, height)
    t_proj = time.time() - t0
    
    N_valid = np.sum(valid & (radii > 0))
    print(f"  2D 投影: {t_proj:.3f}s ({N_valid:,} 有效)")
    
    # Step 4: Tile 密度统计
    t0 = time.time()
    tile_counts, total_touches = compute_tile_density(
        mean2d, radii, valid, width, height, tile_size)
    t_tile = time.time() - t0
    print(f"  Tile 统计: {t_tile:.3f}s")
    
    # Step 5: 生成报告
    report = print_analysis_report(
        tile_counts, total_touches, width, height, 
        tile_size, N, N_valid, K_threshold=args.K)
    
    # Step 6: 保存结果
    script_dir = Path(__file__).parent.parent
    if args.output:
        output_path = args.output
    else:
        output_dir = script_dir / "output"
        output_dir.mkdir(exist_ok=True)
        output_path = str(output_dir / "tile_density_report.json")
    
    # 保存 JSON 报告
    full_report = {
        'parameters': {
            'gaussian_count': N,
            'valid_count': int(N_valid),
            'width': width,
            'height': height,
            'tile_size': tile_size,
            'fov_deg': args.fov,
            'K_threshold': args.K,
        },
        'camera': {
            'position': cam_pos.tolist(),
            'scene_center': scene_center.tolist(),
            'scene_extent': float(scene_extent),
        },
        'results': report,
        'radius_stats': {
            'mean': float(radii[valid].mean()) if N_valid > 0 else 0,
            'max': float(radii[valid].max()) if N_valid > 0 else 0,
            'min': float(radii[valid & (radii > 0)].min()) if N_valid > 0 else 0,
        }
    }
    
    with open(output_path, 'w') as f:
        json.dump(full_report, f, indent=2)
    print(f"\n[OK] 报告已保存: {output_path}")
    
    # 保存直方图
    hist_path = output_path.replace('.json', '_histogram.txt')
    save_histogram_text(tile_counts, hist_path)
    
    print(f"\n{'=' * 70}")
    print(f"  总耗时: {t_cov + t_proj + t_tile:.3f}s")
    print(f"{'=' * 70}")
    
    return 0 if report['over_k'] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
