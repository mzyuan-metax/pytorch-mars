# pytorch-mars

## 概述

PyTorch 是主流的开源深度学习训练与推理框架。本仓库是其 Mars HTHPCC（hpcc）源码移植版：保持 PyTorch 算法与接口，完成到 hpcc 工具链（`htcc` 编译器 + `cu-bridge` CUDA 兼容层、通信库 hccl）的适配，并已在真实 Mars GPU 上完成构建、算子精度与框架测试的全链验证。Mars 栈保留 PyTorch 的 `torch.cuda` 设备命名空间（CUDA 兼容语义）——`.cuda()` 是标准 PyTorch API 用法，底层设备栈为 hpcc。

> 上游源：[pytorch/pytorch](https://github.com/pytorch/pytorch)（BSD 风格许可，见 [LICENSE](LICENSE)）。
> **Mars 版本**：`torch2.13.0-hpcc3.10.2.6` ——
> 本仓发布版本标识；其余版本线信息见 tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- 核心 eager 训练/推理主路径（算子精度、框架测试与一致性对照全链验证）
- `torch.cuda` 设备命名空间与 CUDA 兼容语义（`.cuda()` 标准用法）
- hccl 分布式（双卡与分布式稳定性验证通过）
- W4A16 int4mm（`_weight_int4pack_mm` 等；hctlass WQUANT4 groupwise 实做，超出参照基线的净新增益；`qGroupSize ≤ 128`）
- fp32 / fp16 / bf16 算子精度（TF32 关闭口径）

**不支持 / 已知缺口**：
- fp8×fp8 家族（RowwiseScaledMM / ScaledGroupMM）：Mars 硬件不支持（上游新一代架构专用路径）；调用时干净报错、不影响其他功能
- AsyncMM（对称内存异步算子）：深绑新一代架构 TMA warp-specialized 机制，当前硬件无法承载（平台/架构限制，待 Mars 栈成熟）
- GroupMM bf16 fast path 为 SDK 能力缺口（fallback 路径可用：数值正确、性能低于 fast path）
- torch.compile / AOTInductor 支持面不完整（triton 生态包未随核心 wheel 分发；核心 eager 主路径不受影响）

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 2.13 | 当前主线（2.13 版本线）：构建/算子精度/框架测试全链验证（数据见 AGENTS.md） |
| `2.0` | 2.0 | PyTorch 2.0 版本线（详见 AGENTS.md） |
| `2.4` | 2.4 | PyTorch 2.4 版本线（详见 AGENTS.md） |
| `2.6` | 2.6 | PyTorch 2.6 版本线（详见 AGENTS.md） |
| `2.8` | 2.8 | PyTorch 2.8 版本线（详见 AGENTS.md） |
| `2.10` | 2.10 | PyTorch 2.10 版本线（详见 AGENTS.md） |
| `2.13` | 2.13 | PyTorch 2.13 版本线（与 main 同线） |
| `2.15` | 2.15 | PyTorch 2.15 版本线（详见 AGENTS.md） |

## 编译

前置条件：HPCC SDK + cu-bridge 编译器包装环境（`nvcc→cucc→htcc`）与完整子模块（离线依赖 wheel 预置方式见 AGENTS.md）；构建约 2 GB 内存/job、磁盘 ≥40 GB。

```bash
git submodule update --init --recursive
source hpcc_tools/env.sh   # HPCC 环境（或按 AGENTS.md 手动设置）
bash hpcc_tools/build_and_run.sh --hpcc_path /opt/hpcc --py_setup_cmd bdist_wheel --max_jobs $(nproc)
```

完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 验证

```bash
pip install --no-index --no-deps dist/torch-*.whl
python -c "import torch; print(torch.ones(2).cuda())"
```

测试条件：Mars GPU 真卡；安装后设备张量创建正常；算子精度、框架测试与参照 wheel 一致性对照全链验证（G0–G4）；逐项测试数据见 [AGENTS.md](AGENTS.md)。

## 运行

```python
import torch
x = torch.ones(2).cuda()   # 标准 PyTorch API；底层设备栈为 hpcc
```

- 部署：`pip install --no-index --no-deps dist/torch-*.whl`
- 模型：核心 eager 训练/推理主路径；torch.compile / AOTInductor 支持面不完整（缺口见 AGENTS.md）
- 算子性能：无统一基准数据；算子精度、框架测试与稳定性数据见 [AGENTS.md](AGENTS.md)

## Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（BSD 风格许可）。若对您的研究有帮助，请引用原始工作（见 [CITATION.cff](CITATION.cff)）。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
