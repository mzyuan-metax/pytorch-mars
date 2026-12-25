# pytorch-mars

## 1. 概述

PyTorch 是一个 Python 包，提供两大高级功能：张量计算（类 NumPy，具备强 GPU
加速）与构建在 tape-based autograd 系统上的深度神经网络。本工程是 PyTorch 的
Mars HTHPCC 支持版本：基于官方 PyTorch v2.14.0 源码适配 Mars HTHPCC 软件栈
（htcc 编译器、hccl 通信库、cu-bridge CUDA 兼容层），并已在 Mars GPU 真机完成
构建、功能、分布式与冒烟验证的全链闭环（功能 27/27、分布式 5/5、CA-1 冒烟
14/14）。设备命名空间保留标准 PyTorch `torch.cuda` API（CUDA 兼容语义）。

> 上游源：[pytorch/pytorch](https://github.com/pytorch/pytorch)（BSD 风格许可，见 [LICENSE](LICENSE)）。

### 版本

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `2.0` | 2.0.0 | 已发布：cp310 历史基线 |
| `2.4` | 2.4.0 | 已发布：功能 27/27 + 分布式 5/5 |
| `2.6` | 2.6.0 | 已发布：2.4 适配层三方合并 |
| `2.8` | 2.8.0 | 已发布：工具链重适配 |
| `2.10` | 2.10.0 | 已发布：历史基线重适配 |
| `2.13` | 2.13.0 / 2.13.1 | 已发布：G0–G4 全链门禁；int4mm 转支持 |
| `2.14` | 2.14.0 | **本分支**：全量构建 + 功能 27/27 + 分布式 5/5 + CA-1 冒烟 14/14；2.14 线构建门禁闭环（kineto 世代对齐、nccl2 hccl 版本缺口门控等） |
| `2.15` | 2.15.0 | 已发布：分布式启用；功能 27/27 + 分布式 5/5 + CA-1 14/14 |
| `main` | 2.17.0a0（上游 main） | 在 main 分支迭代（上游 main 基线 + Mars HTHPCC 适配） |

> 版本线与发布标识（含 SDK 版本）见 [AGENTS.md](AGENTS.md) 与 tags；本节只记上游版本。

## 2. 特性

**支持**：

- 张量计算与 autograd（fp32/fp16/bf16；GPU 经 hpcc 后端，`torch.cuda` 命名空间保留）
- 核心算子精度：add/matmul/conv2d/softmax/layer_norm/归约/cat/embedding/relu/silu 等 × GPU vs CPU 真机对照（13 精度项，TF32 关闭保公平）
- int4mm（W4A16，`_weight_int4pack_mm`）：hctlass WQUANT4 groupwise 实做（2.13 适配层继承，2.13 真卡 24/24 实测；2.14 未单独复测，如实标注；限制 `qGroupSize ≤ 128`）
- 混合精度：fp16/bf16 autocast（`torch.autocast("cuda", ...)`）
- 分布式：传统 ProcessGroupNCCL 后端（hccl）——all_reduce/all_gather/broadcast/双卡训练参数同步
- 训练循环、checkpoint 位精确往返
- CUDA extension 两套路径（setuptools 打包 + JIT compile）与 libtorch C++ API（见 [mars/samples/](mars/samples/)）

**不支持 / 已知限制**（细节见 [AGENTS.md](AGENTS.md) §7 与 [mars/reports/](mars/reports/)）：

- fp8×fp8 GEMM（RowwiseScaledMM/ScaledGroupMM）：Mars 硬件不支持（上游 sm90 专用路径），运行时干净报错
- GroupMM bf16 fast path：SDK 能力缺口，fallback 路径数值正确、性能降级
- AsyncMM 等 sm90 级特性（TMA/CUtensorMap）：架构不匹配，USE_HPCC 门控关闭（本分支对 static_launcher TMA 描述符路径新增门控）
- torchcomms/nccl2 新后端：hccl 版本缺口（缺上游新后端引用的 NCCL 2.27+/2.28+/2.29+ API 与 config 字段），`!USE_HPCC` 门控关闭；传统 ProcessGroupNCCL 后端可用（分布式 5/5）
- torch.compile / AOTInductor：支持面不完整（triton 生态包未随核心 wheel 分发）；eager 主路径不受影响
- special.i1/i1e CUDA Half/BFloat16：干净报错（上游潜在缺陷 ACL-12239 + jiterator hpcc 下关闭）

## 3. 功能

- 训练/推理主路径（eager）：张量运算、nn 模块、优化器、损失函数
- 混合精度训练（autocast fp16/bf16）与量化推理（int4mm W4A16 实做，2.13 适配层继承）
- 分布式数据并行与参数同步（hccl 后端，torchrun 启动）
- 模型量化工作流：权重 int4 打包（`_convert_weight_to_int4pack_mm`）+ W4A16 GEMM
- cpp_extension / libtorch 生态（CUDA extension JIT 与打包两条路径）

**测试覆盖**：

| 覆盖类别 | 覆盖率 | 清单 |
|---|---|---|
| 算子 | 验证口径内 13 精度项（11 GPU vs CPU 对照 + 2 fp16 抽查）全过 + torch.where 位精确 4/4（int4mm 为 2.13 实测 24/24 转支持项，2.14 代码继承未复测） | [ops-coverage.md](mars/reports/ops-coverage.md) |
| 函数 API | 46/46（功能 27 + 分布式 5 + CA-1 14），支持率 100% | [api-coverage.md](mars/reports/api-coverage.md) |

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

## 6. 验证

```bash
pip install --no-index --no-deps dist/torch-2.14.0a0+torch2.14.0a0.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl
python -c "import torch; print(torch.__version__); print(torch.ones(2).cuda())"
python mars/tests/functional_test.py 2.14.0a0
torchrun --nproc_per_node=2 mars/tests/dist_test.py
```

> 详细验证条件与用法见 [mars/QUICK_START.md](mars/QUICK_START.md)；逐项清单见 [mars/reports/](mars/reports/)。

## 7. 运行（Demo）

```bash
bash mars/samples/libtorch_demo/run_libtorch_demo.sh
bash mars/samples/cpp_extension_cuda_demo/run_cpp_extension_cuda_demo.sh
```

> 详细运行说明见 [mars/QUICK_START.md](mars/QUICK_START.md)；Demo 案例见 [mars/samples/](mars/samples/)。

## 8. Requirements

**硬件**：Mars GPU（验证环境 2× 64GB；单卡即可功能验证，分布式需双卡）。

**软件门槛**：HTHPCC SDK ≥ 3.10.2.6（含 htcc 编译器、cu-bridge、hccl/hcdnn/hcblas/hcpti）；Linux x86_64；GPU 驱动（KMD）已装且 `/dev/htcd` 设备节点可用（用户在 video 组）。

**关键依赖**（完整精确版本见 [mars/DEPS.md](mars/DEPS.md)，安装见 `mars/scripts/install_deps.sh`）：

| 依赖 | 版本 | 说明 |
|---|---|---|
| Python | 3.12（cp312） | 构建与运行（本分支 wheel 对应 cp312） |
| HTHPCC SDK（hpcc） | ≥ 3.10.2.6 | 编译器 / cu-bridge / 通信与数学库 |
| gcc/g++ + make | 11.4 / 4.3（Ubuntu 22.04 基线） | 宿主编译 |
| numpy/cmake/setuptools 等构建依赖 | 见 DEPS.md | 47 个离线 wheel（wheelhouse） |

## 9. Release 情况

本分支（2.14）已完成适配与真卡验证，**尚未发布 tag / Release**（发布决策后
按版本规范打标并发布预编译 wheel）；当前分支产物与验证数据见
[AGENTS.md](AGENTS.md) §1/§6 与 [mars/docs/PORT-HISTORY.md](mars/docs/PORT-HISTORY.md)。
许可与引用：见 [LICENSE](LICENSE)（BSD 风格）；若对您的研究有帮助，请引用原始工作
（上游 bibtex 见 [README_PYTORCH.md](README_PYTORCH.md)）。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
