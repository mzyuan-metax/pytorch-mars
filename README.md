# pytorch-mars

## 概述

PyTorch 是一个 Python 包，提供强 GPU 加速的张量计算与基于 tape-based autograd 的深度神经网络。
本项目是 PyTorch 的 Mars HTHPCC（hpcc）源码移植版（版本分支 `2.8`）：基线为对应版本的官方 PyTorch，
注入 Mars 适配层（命名空间迁移 + hpcc 工具链适配：htcc 编译器 + cu-bridge CUDA 兼容层），
从源码构建并已在 Mars GPU 上提供安装验证。

> 上游源：[pytorch/pytorch](https://github.com/pytorch/pytorch)（BSD 风格许可，见 [LICENSE](LICENSE)）。
> **Mars 版本**：`torch2.8.0-hpcc3.10.2.6`——
> 本仓发布版本标识；其余版本线信息见 tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- `torch.cuda` API 命名空间（CUDA 兼容语义，cu-bridge CUDA 兼容层）
- 基础训练/推理常用算子（matmul、conv2d、softmax、layer_norm 等，fp32/fp16/bf16）、autocast、checkpoint 保存/加载
- 分布式：hccl 后端（all_reduce/all_gather/broadcast 等，torchrun 多卡）
- 设备管理、流/事件等运行时特性（hc_runtime）

**不支持 / 已知限制**：
- jiterator（NVRTC JIT 编译）在 hpcc 下关闭，自动走非 JIT 路径
- `torch.special.i1` / `torch.special.i1e` 不支持 Half/BFloat16 输入（干净报错；float/double 正常，`i0`/`i0e` 全 dtype 正常）
- 新一代 NVIDIA GPU 专属特性（fp8×fp8 GEMM、AsyncMM 等）不适用于 Mars GPU

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 2.13.0 | 当前基线：真卡全链验证（构建/算子精度/框架测试/质量门禁） |
| `2.8` | 2.8.0 | 完整构建环境变量 + build_and_run.sh/setup.py 入口；支持/不支持项清单 |

## 编译

前置条件：Mars 软件栈已安装（hpcc SDK，含 htcc 编译器、cu-bridge、hccl/hcdnn/hcblas 等库）与 Python 构建环境就绪（具体版本要求见 main 分支 AGENTS.md）；每次构建使用独立 cu-bridge farm（`CUBRIDGE_HOME`）以避免并行构建竞态。

```bash
git submodule update --init --recursive
source hpcc_tools/env.sh
bash hpcc_tools/build_and_run.sh --hpcc_path /opt/hpcc --py_setup_cmd bdist_wheel --max_jobs $(nproc)
# 或直接构建：python setup.py bdist_wheel
```

构建成功后 wheel 位于 `dist/` 目录。
完整构建环境、依赖与实机注意事项见 main 分支 `AGENTS.md`（本分支 [AGENTS.md](AGENTS.md) 为版本线要点入口）。

## 验证

```bash
pip install --no-index --no-deps dist/torch-*.whl
python -c "import torch; print(torch.__version__); print(torch.ones(2).cuda())"
```

预期输出 `tensor([1., 1.], device='cuda:0')`（torch import + GPU 张量冒烟）。
测试条件：Mars GPU 真卡；分布式验证需多卡与 torchrun；逐项测试数据见 main 分支 AGENTS.md。

## 运行

```bash
pip install --no-index --no-deps dist/torch-*.whl
python -c "import torch; print(torch.ones(2).cuda())"
```

- 运行前需设置 Mars 软件栈环境变量（`HPCC_PATH` 及对应 `PATH`/`LD_LIBRARY_PATH`/头文件路径；完整配置见 main 分支 AGENTS.md）
- Demo 案例 / 模型 / 算子性能：本分支无专项记录，见 main 分支文档

## Release 情况

本版本线各版本以独立 tag 发布，预编译 wheel 见附件；tag 与附件明细见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（BSD 风格许可）；若对您的研究有帮助，请引用原始工作（见 [CITATION.cff](CITATION.cff)）。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.