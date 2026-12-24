# PERF — 性能基准与优化台账

> 口径（mars-hpcc-github §6A.15）：不强制相对基线，但必须记录对照口径与
> 真实测得的绝对值；不造假、不因缺基线卡流程。原始数据入 `benchmarks/`。

## 1. 当前状态（诚实记录）

本分支（main，上游 main 2.17.0a0 基线）的验证门禁聚焦**正确性**（功能测试
27/27、分布式 5/5、CA-1 冒烟 14/14、CA-1 wheel 自检全过，2026-12-24/25
远程真卡实跑），**系统性性能基准尚未开展**。已知真机实测数据仅有通信侧
冒烟基线（见 §2）；计算侧基准（matmul/conv TFLOPS、训练吞吐）列为待办（§4）。

## 2. 已知真机实测数据

| 项 | 数值 | 测试条件 | 来源 |
|---|---|---|---|
| hccl all_reduce 平均总线带宽 | 1.80–1.84 GB/s | 2× Mars GPU 双卡，1K–1M 小消息，all_reduce_perf，#wrong=0 | G0 环境验收（ENV.md §5） |

## 3. 平台特性优化台账

本分支（main）适配阶段以正确性优先，**暂无已完成的性能优化项**；以下为已知
性能面缺口登记（后续迭代实做后按台账口径补全：优化前/后/收益/回退条件）。

| 项 | 性质 | 现状 | 依托的 Mars 平台特性 | 后续 |
|---|---|---|---|---|
| SDMA 快速路径（hcclAllReduceExt 类）未移植到 nccl2 新后端 | 性能面缺口（正确性不受影响，走标准集合路径） | 传统 ProcessGroupNCCL 后端（hccl）功能正确（分布式 5/5） | HCCL 集合通信 / SDMA | 后续迭代移植（KNOWN-ISSUES A.10） |

> 历史口径：2.13 分支的 int4mm hctlass 实做（净新增益）与 GroupMM bf16
> fallback 台账见 2.13 分支 mars/PERF.md（版本分支各自承载，不回填本分支）。

## 4. 待办基准（计划口径，未实测不预填数据）

- 计算侧：matmul（fp32/TF32/fp16/bf16，S/M/L 档）、conv2d/conv3d —— GPU vs
  CPU 精度之外的吞吐/延迟绝对值（torch.utils.benchmark 或手写 CUDA event）。
- 训练侧：典型模型训练循环吞吐（it/s）与显存占用（functional_test 训练循环
  已验证正确性，未测性能）；benchmarks/hpcc_tools/ 模型基准脚本在位
  （run_huggingface_models.sh / run_timm_models.sh / run_torchbench.sh，
  继承适配层，未跑出本分支台账数据）。
- 通信侧：all_reduce/all_gather 大消息带宽曲线、多卡扩展性；nccl2 新后端
  SDMA 快速路径移植后的同口径对照。
- 脚本与原始结果落 `benchmarks/`。