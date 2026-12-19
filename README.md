# pytorch-mars

## 概述

PyTorch 是一款流行的开源机器学习库，被广泛用于深度学习、自然语言处理、计算机视觉等任务。
本项目是 PyTorch 的 Mars HTHPCC（hpcc）源码移植版（版本分支 `2.6`）：保持 PyTorch 算法与接口，
源码含 `USE_HPCC` 编译门控与 hpcc 构建工具链（`hpcc_tools/`），通过 cu-bridge CUDA 兼容层完成
Mars GPU backend 适配。本分支 README 曾保留上游原文，本文件起恢复仓库七节规范。

> 上游源：[pytorch/pytorch](https://github.com/pytorch/pytorch)（BSD 风格许可，见 [LICENSE](LICENSE)）。
> **Mars 版本**：`torch2.6.0-hpcc3.10.2.6`——
> 本仓发布版本标识；其余版本线信息见 tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- Mars GPU backend 适配：源码含 `USE_HPCC` 编译门控与 `hpcc_tools` 构建工具链（cu-bridge CUDA 兼容层）
- wheel 打包（`bdist_wheel`）与 pip 安装

**不支持 / 已知限制**：
- 本分支为早期存档版本线，文档未列支持/不支持清单，亦未保留真卡验证记录；当前线情况见 main 分支 README / AGENTS.md

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 2.13.0 | 当前基线：真卡全链验证（构建/算子精度/框架测试/质量门禁） |
| `2.6` | 2.6.0 | 早期版本线：USE_HPCC 门控 + hpcc_tools 构建工具链；README 曾为上游原文（本次恢复七节规范） |

## 编译

前置条件：Mars 软件栈已安装（hpcc SDK，含 htcc 编译器、cu-bridge、hc_runtime/hcdnn/hccl 库）与 Python 构建环境就绪（具体版本要求见 main 分支 AGENTS.md）。

```bash
git submodule update --init --recursive
bash hpcc_tools/build_and_run.sh --hpcc_path /opt/hpcc --py_setup_cmd bdist_wheel
```

`build_and_run.sh` 封装 `build_and_run_impl.sh`（含 cu-bridge 构建锁与容器环境适配）；构建成功后 wheel 位于 `dist/` 目录。
完整构建环境、依赖与实机注意事项见 main 分支 `AGENTS.md`（本分支 [AGENTS.md](AGENTS.md) 为版本线存档入口）。

## 验证

```bash
python -m pip install --no-index --no-deps dist/torch-*.whl
python -c "import torch; print(torch.ones(2).cuda())"
```

预期输出 `tensor([1., 1.], device='cuda:0')`（torch import + GPU 张量冒烟）。
测试条件：Mars GPU 真卡；本分支未记录逐项测试数据，当前线验证基线见 main 分支 AGENTS.md。

## 运行

```bash
python -m pip install torch-*.whl
python -c "import torch; print(torch.ones(2).cuda())"
```

- 运行前需设置 Mars 软件栈环境变量（`HPCC_PATH` 及对应 `PATH`/`LD_LIBRARY_PATH`；完整配置见 main 分支 AGENTS.md）
- Demo 案例 / 模型 / 算子性能：本分支无专项记录，见 main 分支文档

## Release 情况

本版本线各版本以独立 tag 发布，预编译 wheel 见附件；tag 与附件明细见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（BSD 风格许可）；若对您的研究有帮助，请引用原始工作（见 [CITATION.cff](CITATION.cff)）。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.