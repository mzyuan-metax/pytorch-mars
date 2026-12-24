# 函数 API 覆盖清单（api-coverage）— pytorch-mars 2.13

> 四态口径同 ops-coverage.md。本清单对应 G3 框架测试与配套真机验证
> （测试代码与用法见 ../tests/）。

**结论：152/152 通过，支持率 100%（验证口径内）**——G3 框架测试 152/152
（P0 102/102、P1 50/50，P0/P1 100%），Mars GPU 双卡真机；G4 签署
2026-12-16（qa 独立复算一致，P0 102 条全量复跑通过）。

## ✅ 支持（真卡实测）

### G3 框架测试 — 152/152

| 优先级 | 项数 | 结果 | 内容口径 |
|---|---|---|---|
| P0（核心功能） | 102 | 102/102（100%） | 版本/CUDA 元数据、基础张量与算子语义、训练主路径等核心面；逐条 outcome=passed、nodeid 无缺失（qa 原始日志核对 + 全量复跑） |
| P1（扩展功能） | 50 | 50/50（100%） | 扩展 API 面（如 collate/matmul bmm/grouped 与 depthwise conv/bytesio 往返/view 错误分支等，qa ≥10% 分层抽样复跑通过） |
| 合计 | 152 | 152/152 | nodeid 全局唯一、duration 在案 |

### 配套验证（同口径）

| 项 | 结果 | 说明 |
|---|---|---|
| G2 算子精度矩阵 | 445 PASS / 0 FAIL | 见 ops-coverage.md（GPU vs CPU，TF32 关闭） |
| int4mm（W4A16） | 24/24 | ⬆️ 转支持（CPU 参考 ground truth） |
| 分布式 | torchrun 2-rank hccl all_reduce 数值正确 | G2 stability 套件（CA-3.6 分布式达成） |
| 一致性对照（CA-2.1） | torch.ops schema 4362=4362 全等 | 与参照构建对照，verdict=pass / unclassified=0 / defects=0 |

## ❌ 不支持（原因具体）

| 项 | 原因 | 处置 |
|---|---|---|
| AsyncMM 家族（async_input_mm 等对称内存异步算子） | sm90 TMA warp-specialized 架构不匹配；hccl 缺 chunk-signal/wait 原语 | USE_HPCC 排除 + stub 保 schema（决策：接受文档化缺口） |
| fp8 GEMM 家族（`_scaled_mm` fp8 路径等） | Mars 硬件不支持 fp8×fp8 GEMM（上游 sm90 专用） | `!USE_HPCC` 门控，运行时干净报错 |
| torch.compile / AOTInductor 完整面 | triton 生态包未随核心 wheel 分发 | eager 主路径不受影响；口径外如实标注 |

## ⏳ 初判不支持（待深挖）

- 无。

## 覆盖率结论

验证口径内（G3 框架测试 152 + G2 算子矩阵 + int4mm）：**152/152，支持率
100%**；不支持项均为硬件/架构/SDK/上游缺陷定性项（原因见上表），不计入
口径内分母。