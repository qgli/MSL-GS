# MSL-GS: Apple Silicon Native 3DGS 渲染引擎

**从第一性原理出发，为 16GB UMA 架构的 M1/M4 芯片打造的纯血、全链路、异构协同 3D 高斯溅射渲染引擎。**

## 架构核心

| 设计支柱 | 技术路径 | 取代的传统方案 |
|----------|----------|----------------|
| **Zero-Copy 2.0** | UMA 共享内存 + `MTLSharedEvent` 双缓冲流水线 | CPU↔GPU 数据拷贝 |
| **TBDR 片上微排序** | Threadgroup Memory 内 Bitonic Sort + Imageblocks | 全局 Radix Sort |
| **128B 缓存行对齐** | `alignas(128)` Hot/Cold Payload 隔离 | 扁平张量散乱读取 |
| **CPU NEON 异构协同** | Accelerate 框架 SH 预计算卸载至 Firestorm 核 | GPU 全量 SH 评估 |

## 项目结构

```
engine/          C++/Objective-C++ 核心渲染引擎
shaders/         Metal Shading Language 着色器
python/mslgs/    Python 前端接口（pybind11）
tests/           C++ 单元测试 + Python 集成测试
docs/            架构文档、数学推导、性能报告
tools/           开发实用工具
```

## 构建与运行

```bash
# 1. 创建 Conda 环境
conda env create -f environment.yaml
conda activate mslgs

# 2. 编译 C++ 引擎（CMake）
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(sysctl -n hw.ncpu)

# 3. 运行测试
ctest --test-dir build --output-on-failure
```

## 参考

- **Metal-GS (v0.3.1)**: 本项目的前身，基于 PyTorch MPS 的可微渲染器
- **架构白皮书**: [MSLgs.md](MSLgs.md)

## 许可证

Apache 2.0
