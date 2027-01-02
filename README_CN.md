# pytorch-mars

[English](README.md)

## 1. 概述

PyTorch 是一个开源机器学习框架，提供两大高级能力：张量计算（类 NumPy，具备强
GPU 加速）与构建在 tape-based autograd 系统上的深度神经网络。本工程是 PyTorch
的 Mars HTHPCC 移植版本：

1. **基线**：基于官方 PyTorch v2.16.0 源码树适配。
2. **目标栈**：Mars HTHPCC 软件栈——htcc 编译器、hccl 通信库、cu-bridge CUDA
   兼容层。
3. **验证**：2.16 基线代码移植完成，构建与真机验证待补；2.15 线已在
   Mars GPU 真机完成全链闭环（见版本矩阵）。
4. **兼容性**：保留标准 PyTorch `torch.cuda` 设备命名空间（CUDA 兼容语义）。

> 上游源：[pytorch/pytorch](https://github.com/pytorch/pytorch)（BSD 风格许可，
> 见 [LICENSE](LICENSE)）。

### 版本

| 上游版本 | 分支 | 状态 | 要点 |
|---|---|---|---|
| 2.0.0 | `2.0` | 已发布 | cp310 历史基线 |
| 2.4.0 | `2.4` | 已发布 | 功能 27/27 + 分布式 5/5 |
| 2.6.0 | `2.6` | 已发布 | 2.4 适配层三方合并 |
| 2.8.0 | `2.8` | 已发布 | 工具链重适配 |
| 2.10.0 | `2.10` | 已发布 | 历史基线重适配 |
| 2.13.0 | `2.13` | 已发布 | G0–G4 全链门禁；int4mm 转支持 |
| 2.13.1 | `2.13` | 已发布 | 2.13 线补丁口径 |
| 2.14.0 | `2.14` | 已发布 | 2.13 适配层三方合并；功能 27/27 + 分布式 5/5 + CA-1 14/14 |
| 2.15.0 | `2.15` | 已发布 | 分布式启用；功能 27/27 + 分布式 5/5 + CA-1 14/14 |
| 2.15.0 | `main` | 现 main | main＝最新移植版本线：承载 2.15.0 适配（2026-12-31 老板裁决定向对齐） |
| 2.16.0 | `2.16` | 本分支 | 2.15 适配线三方合并移植至官方 v2.16.0 基线；构建/真机验证待补 |
| 2.17.0a0（上游 main） | `main-2.17-archive` | 已归档 | 原 main 线（上游 main 基线，未发布）；2026-12-31 归档为对齐回退锚点 |

> 版本线与发布标识（含 SDK 版本）见 [AGENTS.md](AGENTS.md) 与 tags；本节只记
> 上游版本。

## 2. 特性

**支持**：

- 张量计算与 autograd（fp32/fp16/bf16；GPU 经 hpcc 后端，`torch.cuda`
  命名空间保留）
- 核心算子精度矩阵：add / matmul / conv2d / softmax / layer_norm / reduce /
  cat / embedding / relu / silu 等 × fp32/fp16（真机 GPU vs CPU 对照）
- int4mm（W4A16，`_weight_int4pack_mm`）：hctlass WQUANT4 groupwise 实做
  （超参照基线的净新增益；限制 `qGroupSize ≤ 128`）
- 混合精度：fp16/bf16 autocast（`torch.autocast("cuda", ...)`）
- 分布式：hccl NCCL 后端（2.15 线：传统 ProcessGroupNCCL 后端已验证——
  all_reduce / all_gather / broadcast / 双卡训练参数同步；2.16 基线上游
  移除传统后端，nccl2 后端携 hpcc 门控，真机可用性待验证）
- 训练循环、checkpoint 位精确往返
- CUDA extension 两套路径（setuptools 打包 + JIT compile）与 libtorch C++
  API（见 [mars/samples/](mars/samples/)）

**不支持 / 已知限制**（细节见 [AGENTS.md](AGENTS.md) §7 与
[mars/reports/](mars/reports/)）：

- fp8×fp8 GEMM（RowwiseScaledMM/ScaledGroupMM）：Mars 硬件不支持（上游
  sm90 专用路径），运行时干净报错
- GroupMM bf16 fast path：SDK 能力缺口，fallback 路径数值正确、性能降级
- AsyncMM 等 sm90 级特性（TMA/CUtensorMap）：架构不匹配，USE_HPCC 门控关闭
- symm_mem NCCL/CUDA 后端：hcpti 缺驱动 API 句柄导出/导入——干净降级
  （不变）；nccl2 后端（2.16 基线唯一 NCCL 后端）携 hpcc config 字段
  门控，真机可用性待验证
- torch.compile / AOTInductor：支持面不完整（triton 生态包未随核心 wheel
  分发）；eager 主路径不受影响
- special.i1/i1e CUDA Half/BFloat16：干净报错（上游潜在缺陷 ACL-12239 +
  jiterator hpcc 下关闭）

## 3. 功能

1. 训练/推理主路径（eager）：张量运算、nn 模块、优化器、损失函数
2. 混合精度训练（autocast fp16/bf16）与量化推理（int4mm W4A16 实做）
3. 分布式数据并行与参数同步（hccl 后端，torchrun 启动）
4. 模型量化工作流：权重 int4 打包（`_convert_weight_to_int4pack_mm`）+
   W4A16 GEMM
5. cpp_extension / libtorch 生态（CUDA extension JIT 与打包两条路径）

**测试覆盖**：

| 覆盖类别 | 覆盖率 | 清单 |
|---|---|---|
| 算子 | 验证口径内 13 精度项 × fp32/fp16 全过 + torch.where 位精确 + int4mm 24/24（转支持） | [ops-coverage.md](mars/reports/ops-coverage.md) |
| 函数 API | 46/46（功能 27 + 分布式 5 + CA-1 14），支持率 100% | [api-coverage.md](mars/reports/api-coverage.md) |

> 不涉及的类别不列行。不支持项与原因见各清单文件；逐项数据与方法见
> [AGENTS.md](AGENTS.md) §6。覆盖率为 2.15 线真机基线（r27）；2.16 线
> 待真机验证。

## 4. 提示词

复制以下提示词给 AI agent（完整版与约束见
[mars/PROMPT.md](mars/PROMPT.md)）：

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

> 详细步骤、环境与注意事项见 [mars/QUICK_START.md](mars/QUICK_START.md)；
> 依赖见第 8 节。

## 6. 验证

```bash
pip install --no-index --no-deps dist/torch-2.16.0+torch2.16.0.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl
python -c "import torch; print(torch.__version__); print(torch.ones(2).cuda())"
python mars/tests/functional_test.py 2.16.0
torchrun --nproc_per_node=2 mars/tests/dist_test.py
```

> 详细验证条件与用法见 [mars/QUICK_START.md](mars/QUICK_START.md)；逐项清单
> 见 [mars/reports/](mars/reports/)。

## 7. 运行（Demo）

```bash
bash mars/samples/libtorch_demo/run_libtorch_demo.sh
bash mars/samples/cpp_extension_cuda_demo/run_cpp_extension_cuda_demo.sh
```

> 详细运行说明见 [mars/QUICK_START.md](mars/QUICK_START.md)；Demo 案例见
> [mars/samples/](mars/samples/)。

## 8. Requirements

**硬件**：Mars GPU（验证环境 2× 64GB；单卡即可功能验证，分布式需双卡）。

**软件门槛**：HTHPCC SDK ≥ 3.10.2.6（含 htcc 编译器、cu-bridge、
hccl/hcdnn/hcblas/hcpti）；Linux x86_64；GPU 驱动（KMD）已装且 `/dev/htcd`
设备节点可用（用户在 video 组）。

**关键依赖**（完整精确版本见 [mars/DEPS.md](mars/DEPS.md)，安装见
`mars/scripts/install_deps.sh`）：

| 依赖 | 版本 | 说明 |
|---|---|---|
| Python | 3.12（cp312） | 构建与运行（本分支 wheel 对应 cp312） |
| HTHPCC SDK（hpcc） | ≥ 3.10.2.6 | 编译器 / cu-bridge / 通信与数学库 |
| gcc/g++ + make | 11.4 / 4.3（Ubuntu 22.04 基线） | 宿主编译 |
| numpy/cmake/setuptools 等构建依赖 | 见 DEPS.md | 47 个离线 wheel（wheelhouse） |

## 9. Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。
2.16 线暂无发布（待真机验证）。本分支发布标识与 wheel 校验见
[AGENTS.md](AGENTS.md) §1 与
[mars/docs/PORT-HISTORY.md](mars/docs/PORT-HISTORY.md)。

许可与引用：见 [LICENSE](LICENSE)（BSD 风格）；若对您的研究有帮助，请引用
原始工作（上游 bibtex 见 [README_PYTORCH.md](README_PYTORCH.md)）。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.