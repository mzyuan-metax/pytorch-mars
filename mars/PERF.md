# PERF — 性能基准与优化台账

> 口径（mars-hpcc-github §6A.15）：不强制相对基线，但必须记录对照口径与
> 真实测得的绝对值；不造假、不因缺基线卡流程。原始数据入 `benchmarks/`。

## 1. 当前状态（诚实记录）

本移植的验证门禁聚焦**正确性**（算子精度 GPU vs CPU 对照、功能/分布式
测试、防假 PASS 符号核验），**系统性性能基准尚未开展**。已知真机实测数据
仅有通信侧冒烟基线（见 §2）；计算侧基准（matmul/conv TFLOPS、训练吞吐）
列为待办（§4）。

## 2. 已知真机实测数据

| 项 | 数值 | 测试条件 | 来源 |
|---|---|---|---|
| hccl all_reduce 平均总线带宽 | 1.80–1.84 GB/s | 2× Mars GPU 双卡，1K–1M 小消息，all_reduce_perf，#wrong=0 | G0 环境验收（ENV.md §5） |

## 3. 平台特性优化台账

本分支（2.4）无专属性能优化项。fallback 型处置（保正确性、性能降级）与
其他版本线已知项（如 GroupMM bf16 fast path，2.6+ 口径、int4mm hctlass
实做，2.13+ 线）统一登记于 docs/KNOWN-ISSUES.md 与 docs/PORT-HISTORY.md，
不在本分支复述。

## 4. 待办基准（计划口径，未实测不预填数据）

- 计算侧：matmul（fp32/TF32/fp16/bf16，S/M/L 档）、conv2d/conv3d —— GPU vs
  CPU 精度之外的吞吐/延迟绝对值（torch.utils.benchmark 或手写 CUDA event）。
- 训练侧：典型模型训练循环吞吐（it/s）与显存占用（functional_test 训练循环
  已验证正确性，未测性能）。
- 通信侧：all_reduce/all_gather 大消息带宽曲线、多卡扩展性。
- 脚本与原始结果落 `benchmarks/`。