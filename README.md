# pytorch-mars

## 1. 概述

PyTorch 是一个 Python 包，提供两大高级功能：张量计算（类 NumPy，具备强 GPU
加速）与构建在 tape-based autograd 系统上的深度神经网络。本工程是 PyTorch 的
Mars HTHPCC 支持版本：基于 PyTorch 2.0 早期适配基线树（适配基线导入，非纯
官方 tag 基线）适配 Mars HTHPCC 软件栈（htcc 编译器、hccl 通信库、cu-bridge
CUDA 兼容层），并已在 Mars GPU 真机完成构建、算子精度、框架测试与分布式验证
的全链闭环。设备命名空间保留标准 PyTorch `torch.cuda` API（CUDA 兼容语义）。

> 上游源：[pytorch/pytorch](https://github.com/pytorch/pytorch)（BSD 风格许可，见 [LICENSE](LICENSE)）。

### 版本

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `2.0` | 2.0.0 | 本分支：早期适配基线树导入 + 工具链适配；全量构建 + 功能 27/27 + 分布式 5/5（**cp310**，上游版本边界） |

> 版本线与发布标识（含 SDK 版本）见 [AGENTS.md](AGENTS.md) 与 tags；本节只记上游版本。

## 2. 特性

**支持**：

- 张量计算与 autograd（fp32/fp16/bf16；GPU 经 hpcc 后端，`torch.cuda` 命名空间保留）
- 核心算子精度矩阵：add/matmul/conv2d/softmax/layer_norm/reduce/cat/embedding/relu/silu 等 × fp32/fp16（GPU vs CPU 真机对照）
- 混合精度：fp16/bf16 autocast（`torch.autocast("cuda", ...)`）
- 分布式：传统 ProcessGroupNCCL 后端（hccl）——all_reduce/all_gather/broadcast/双卡训练参数同步
- 训练循环、checkpoint 位精确往返
- CUDA extension 两套路径（setuptools 打包 + JIT compile）与 libtorch C++ API（见 [mars/samples/](mars/samples/)）
- 模型训练案例集：BERT（含 DDP/AMP/大规模微调）、DLRM、ResNet50（含 AMP/DDP/ImageNet/NGC）、YOLOv5（见 [mars/samples/](mars/samples/)）

**不支持 / 已知限制**（细节见 [AGENTS.md](AGENTS.md) §7 与 [mars/reports/](mars/reports/)）：

- **MHA-BLAS flashattention 后端**（`torch.ops.aten._scaled_dot_product_mha_blas_cuda`）：
  当前 SDK 的 hcblas 未导出该后端符号——算子 schema 与注册保持，运行时干净报错
  （TORCH_CHECK）；注意力请使用 `F.scaled_dot_product_attention`
- **Python 版本边界**：torch 2.0 的 functorch/dynamo 绑定为 CPython ≤3.11 内部
  ABI，本分支 wheel 为 **cp310**（py3.12 不可编译，上游版本边界）
- torch.compile / AOTInductor：支持面不完整（triton 生态包未随核心 wheel 分发）；eager 主路径不受影响

## 3. 功能

- 训练/推理主路径（eager）：张量运算、nn 模块、优化器、损失函数
- 混合精度训练（autocast fp16/bf16）
- 分布式数据并行与参数同步（hccl 后端，torchrun 启动）
- cpp_extension / libtorch 生态（CUDA extension JIT 与打包两条路径）
- 模型训练/微调案例（BERT/DLRM/ResNet50/YOLOv5，见 mars/samples/）

**测试覆盖**：

| 覆盖类别 | 覆盖率 | 清单 |
|---|---|---|
| 算子 | 验证口径内 13 精度项 × fp32/fp16 全过 + torch.where 位精确 + test_cuda_hpcc 套件 141 项通过 | [ops-coverage.md](mars/reports/ops-coverage.md) |
| 函数 API | 32/32（功能 27 + 分布式 5），支持率 100% | [api-coverage.md](mars/reports/api-coverage.md) |

> 不涉及的类别不列行。不支持项与原因见各清单文件；逐项数据与方法见 [AGENTS.md](AGENTS.md) §6。

## 4. 提示词

复制以下提示词给 AI agent（完整版与约束见 [mars/PROMPT.md](mars/PROMPT.md)）：

```text
在 Mars HTHPCC 真机环境安装并验证 pytorch-mars，按序执行、每步报告结果、失败即止：
1. 检测运行环境：ht-smi 确认 Mars GPU；htcc --version 与 libhccl.so 在位（SDK 布局见 mars/ENV.md）；
2. 下载源码：git clone 本仓库 + 目标版本分支，初始化子模块（离线环境注意 gitlink 占位子模块）；
3. 编译：设置 HPCC_PATH 与 cu-bridge 环境，bash mars/scripts/build.sh <版本> <jobs> direct；
4. 安装：pip install --no-index --no-deps dist/<wheel>；
5. 运行验证：import torch CUDA 冒烟 + python mars/tests/functional_test.py <版本> + torchrun 双卡 dist_test。
```

## 5. 编译

```bash
git submodule sync && git submodule update --init --recursive
python setup.py bdist_wheel
```

> 详细步骤、环境与注意事项见 [mars/QUICK_START.md](mars/QUICK_START.md)；依赖见第 8 节。
> 本分支 wheel 对应 **cp310**（Python 3.10）。

## 6. 验证

```bash
pip install --no-index --no-deps dist/torch-2.0.0+mars3.10.2.6-cp310-cp310-linux_x86_64.whl
python -c "import torch; print(torch.__version__); print(torch.ones(2).cuda())"
python mars/tests/functional_test.py 2.0.0
torchrun --nproc_per_node=2 mars/tests/dist_test.py
```

> 详细验证条件与用法见 [mars/QUICK_START.md](mars/QUICK_START.md)；逐项清单见 [mars/reports/](mars/reports/)。

## 7. 运行（Demo）

```bash
bash mars/samples/libtorch_demo/run_libtorch_demo.sh
bash mars/samples/cpp_extension_cuda_demo/run_cpp_extension_cuda_demo.sh
```

> 详细运行说明见 [mars/QUICK_START.md](mars/QUICK_START.md)；Demo 案例清单见 [mars/samples/README.md](mars/samples/README.md)。

## 8. Requirements

**硬件**：Mars GPU（验证环境 2× 64GB；单卡即可功能验证，分布式需双卡）。

**软件门槛**：HTHPCC SDK ≥ 3.10.2.6（含 htcc 编译器、cu-bridge、hccl/hcdnn/hcblas/hcpti）；Linux x86_64；GPU 驱动（KMD）已装且 `/dev/htcd` 设备节点可用（用户在 video 组）。

**关键依赖**（完整精确版本见 [mars/DEPS.md](mars/DEPS.md)，安装见 `mars/scripts/install_deps.sh`）：

| 依赖 | 版本 | 说明 |
|---|---|---|
| Python | 3.10（cp310） | 构建与运行（上游版本边界：functorch/dynamo 绑定 CPython ≤3.11 ABI） |
| HTHPCC SDK（hpcc） | ≥ 3.10.2.6 | 编译器 / cu-bridge / 通信与数学库 |
| gcc/g++ + make | 11.4 / 4.3（Ubuntu 22.04 基线） | 宿主编译 |
| numpy | 1.26.x（1.x API） | torch 2.0 numpy 互操作为 1.x API（PyArray_Descr 等），不兼容 numpy 2.x |
| cmake/setuptools 等构建依赖 | 见 DEPS.md | cp310 离线 wheel（wheelhouse） |

## 9. Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页（本分支
发布标识与 wheel 校验见 [AGENTS.md](AGENTS.md) §1 与 [mars/docs/PORT-HISTORY.md](mars/docs/PORT-HISTORY.md)）。
许可与引用：见 [LICENSE](LICENSE)（BSD 风格）；若对您的研究有帮助，请引用原始工作
（上游 bibtex 见 [README_PYTORCH.md](README_PYTORCH.md)）。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.