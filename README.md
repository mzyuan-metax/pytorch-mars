# pytorch-mars

## 概述

PyTorch 是一个 Python 包，提供强 GPU 加速的张量计算与基于 tape-based autograd 的深度神经网络。
本项目是 PyTorch 的 Mars HTHPCC（hpcc）源码移植版（版本分支 `2.15`）：基线为对应版本的官方 PyTorch，
注入 Mars 适配层（命名空间迁移 + hpcc 工具链适配：htcc 编译器 + cu-bridge CUDA 兼容层），
并恢复 `setup.py` 构建链对接 cu-bridge；已在 Mars GPU 真卡完成功能、分布式与冒烟全链验证。

> 上游源：[pytorch/pytorch](https://github.com/pytorch/pytorch)（BSD 风格许可，见 [LICENSE](LICENSE)）。
> **Mars 版本**：`torch2.15.0-hpcc3.10.2.6`——
> 本仓发布版本标识；其余版本线信息见 tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- `torch.cuda` API 命名空间（CUDA 兼容语义，cu-bridge 提供 CUDA 兼容接口）
- 常用训练/推理算子（add/matmul/conv2d/softmax/layer_norm/reduce/cat/embedding/relu/silu 等，fp32/fp16 精度）、训练循环、checkpoint 位精确往返、autocast
- 分布式：hccl 后端（all_reduce/all_gather/broadcast 等，torchrun 双卡）；传统 ProcessGroupNCCL 后端亦可用
- int4mm（W4A16）量化 GEMM（hctlass WQUANT4 groupwise 路径，限制 `qGroupSize ≤ 128`）
- torch.ao 量化算子随基线保留（经 cu-bridge 兼容路径）

**不支持 / 已知限制**：
- 分布式新后端不可用：torchcomms/nccl2（opt-in）、symm_mem NCCL/CUDA 后端（hccl 缺信号原语、hcpti 与驱动句柄流不兼容）
- jiterator 在 hpcc 下关闭（special 函数走传统 gpu_kernel 路径）
- `torch.special.i1` / `i1e` 不支持 CUDA Half/BFloat16 输入（干净报错；float/double 与 CPU 端全 dtype 正常，`i0`/`i0e` 全 dtype 正常）
- fp8×fp8 GEMM、AsyncMM、TMA/CUtensorMap 等新一代 GPU 专属特性不适用于 Mars GPU（硬件能力缺口，干净报错）
- GroupMM（bf16 grouped mm）仅 fallback 路径（per-group 计算，数值正确；fast path 因 SDK/硬件能力缺口排除）
- torch.compile / AOTInductor 支持面不完整（triton 生态包未随核心 wheel 分发）；eager 主路径不受影响

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 2.13.0 | 当前基线：真卡全链验证（构建/算子精度/框架测试/质量门禁） |
| `2.15` | 2.15.0 | 真卡验证 27/27、5/5、14/14；量化适配（int4mm/autocast）与已知缺口清单 |

## 编译

前置条件：Mars 软件栈已安装（hpcc SDK，含 htcc 编译器、cu-bridge、hccl/hcdnn/hcblas/hcpti 等库）与 Python 构建环境就绪（具体版本要求见 main 分支 AGENTS.md）；每次构建使用独立 cu-bridge farm（`CUBRIDGE_HOME`）以避免并行构建竞态。

```bash
git submodule update --init --recursive
source hpcc_tools/env.sh
bash hpcc_tools/build_and_run.sh --hpcc_path /opt/hpcc --py_setup_cmd bdist_wheel --max_jobs $(nproc)
# 或直接构建：python setup.py bdist_wheel
```

构建成功后 wheel 位于 `dist/` 目录；构建结果请以日志错误行与 wheel 内容（`torch/_C*.so` 在位）为准（构建门禁注意事项见 main 分支 AGENTS.md）。
完整构建环境、依赖与实机注意事项见 main 分支 `AGENTS.md`（本分支 [AGENTS.md](AGENTS.md) 为版本线要点入口）。

## 验证

```bash
pip install --no-index --no-deps dist/torch-*.whl
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count()); print(torch.ones(2).cuda())"
```

预期输出 `True 2` 与 `tensor([1., 1.], device='cuda:0')`（双卡冒烟）。
测试条件：Mars GPU 真卡（双卡；分布式验证经 torchrun --nproc_per_node=2）。
真卡验证结果：功能套件 27/27、分布式 5/5（hccl 双卡）、CA-1 冒烟 14/14 全部通过；逐项测试数据与测试套件说明见本分支 git 历史（旧 README）与 main 分支 AGENTS.md。

## 运行

```bash
pip install --no-index --no-deps dist/torch-*.whl
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count()); print(torch.ones(2).cuda())"
```

- 运行前需设置 Mars 软件栈环境变量（`HPCC_PATH` 及对应 `PATH`/`LD_LIBRARY_PATH`/头文件路径；完整配置见 main 分支 AGENTS.md，或 `source hpcc_tools/env.sh` 后按需补充）
- Demo 案例 / 模型：功能套件覆盖训练循环（loss 下降/无 NaN）与 checkpoint 往返；专项记录见 main 分支文档
- 算子性能：本分支无专项记录

## Release 情况

本版本线各版本以独立 tag 发布，预编译 wheel 见附件；tag 与附件明细见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（BSD 风格许可）；若对您的研究有帮助，请引用原始工作（见 [CITATION.cff](CITATION.cff)）。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.