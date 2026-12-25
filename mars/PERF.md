# PERF — 性能基准与优化台账

> 口径（mars-hpcc-github §6A.15）：不强制相对基线，但必须记录对照口径与
> 真实测得的绝对值；不造假、不因缺基线卡流程。原始数据入 `benchmarks/`。

## 1. 当前状态（诚实记录）

本移植的验证门禁聚焦**正确性**（算子精度 GPU vs CPU 对照、功能/分布式/CA-1
测试、防假 PASS 符号核验），**系统性性能基准尚未开展**。已知真机实测数据
仅有通信侧冒烟基线（见 §2）；计算侧基准（matmul/conv TFLOPS、训练吞吐）
列为待办（§4）。

## 2. 已知真机实测数据

| 项 | 数值 | 测试条件 | 来源 |
|---|---|---|---|
| hccl all_reduce 平均总线带宽 | 1.80–1.84 GB/s | 2× Mars GPU 双卡，1K–1M 小消息，all_reduce_perf，#wrong=0 | G0 环境验收（ENV.md §5） |

## 3. 平台特性优化台账

| 优化项 | 依托的 Mars 平台特性 | 优化前 | 优化后 | 收益 | 回退条件 | 对应提交/技能 |
|---|---|---|---|---|---|---|
| int4mm（W4A16，`_weight_int4pack_mm`）实做 | hctlass `hctlassGemmScale` WQUANT4 groupwise（htcore1000 MMA） | 参照包即缺口：运行时报错不可用 | 可用，真卡 24/24 通过（2.13 G2；2.14 代码继承，未单独复测） | 净新增益（超参照基线）；CPU 参考实现为 ground truth | `qGroupSize ≤ 128`；K%128≠0 或尾部 N tile 不完整时形状约束（host padding 契约），越界干净报错 | 2.13 分支 int4mm 适配；`mars-hpcc-torch` 技能 S5 |
| GroupMM bf16 fallback 路径 | hcBLAS 通用路径 | NVIDIA fast path 被 htcc 拒绝（cutlass 4.x red.gpu PTX） | fallback 数值正确（per-group 计算），性能较低 | 保可用（正确性优先） | hctlass fast path 为 SDK 能力缺口（hctlassContiguousGroupedGemm 不支持 bf16×bf16），待 SDK 补齐 | KNOWN-ISSUES |

## 4. 待办基准（计划口径，未实测不预填数据）

- 计算侧：matmul（fp32/TF32/fp16/bf16，S/M/L 档）、conv2d/conv3d —— GPU vs
  CPU 精度之外的吞吐/延迟绝对值（torch.utils.benchmark 或手写 CUDA event）。
- 训练侧：典型模型训练循环吞吐（it/s）与显存占用（functional_test 训练循环
  已验证正确性，未测性能）。
- 通信侧：all_reduce/all_gather 大消息带宽曲线、多卡扩展性。
- 脚本与原始结果落 `benchmarks/`。
