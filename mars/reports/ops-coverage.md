# 算子覆盖清单（ops-coverage）— pytorch-mars 2.14

> 四态口径（mars-hpcc-github §5A）：✅ 支持（真卡实测通过）/ ❌ 不支持（原因具体）/
> ⏳ 初判不支持（待深挖，不计入分母）/ ⬆️ 转支持（原初判不支持，经适配转支持）。
> 覆盖率 =（支持 + 转支持）/（支持 + 转支持 + 不支持），仅统计**本版本验证口径内**
> 的算子面；上游全量 aten 算子面（2000+）未逐一实测，如实标注。

**本版本口径**：功能测试算子精度矩阵（13 项 = 11 个 GPU vs CPU 对照项 +
2 个 fp16 抽查项）+ torch.where P0 位精确 + int4mm 家族（代码继承，2.13 实测）。
验证环境：Mars GPU 双卡真机（离线），2026-12-25 远程实跑（功能 27/27）。
2.14 未重跑 2.13 的 G2 445 深度套件，不照搬其数字。

## ✅ 支持（真卡实测）

| 算子/特性 | 说明 | 验证方式/结果 |
|---|---|---|
| add / matmul / conv2d / softmax / layer_norm / sum_reduce / mean_reduce / cat / embedding / relu / silu（11 对照项） | fp32 GPU vs CPU 对照（输入在 CPU 一次生成后搬至设备，双端消费位一致输入） | functional_test 算子精度项，容差分级，TF32 关闭保公平；全过 |
| matmul_fp16 / softmax_fp16（2 个 fp16 抽查项） | CPU fp32 参考 vs GPU fp16（旧版本缺 CPU fp16 matmul，fp32 参考为可信 ground truth） | functional_test fp16 spot checks；全过 |
| torch.where | P0 位精确（GPU vs CPU 位级一致） | functional_test 4 用例（2.13 分派语义修复后回归） |
| int4mm：`_weight_int4pack_mm` / `_convert_weight_to_int4pack_mm`（W4A16） | ⬆️ 转支持（见下）；2.14 代码继承 | 2.13 G2 真卡 24/24（CPU 参考 ground truth）；2.14 未单独复测，如实标注 |
| autocast（fp16/bf16） | `torch.autocast("cuda", ...)` | functional_test autocast 项 |
| 训练循环 / checkpoint 往返 | loss 下降无 NaN / 位精确往返 | functional_test 训练 2 项 + checkpoint 2 项 |

## ⬆️ 转支持

| 项 | 初判 | 转支持 | 记录 |
|---|---|---|---|
| int4mm（W4A16） | 参照包即缺口（运行时报错 "not available for build"） | 2026-12-16 / 2.13：hctlass `hctlassGemmScale` WQUANT4 groupwise 实做，真卡 24/24 | docs/PORT-HISTORY.md 转支持记录 |

## ❌ 不支持（原因具体）

| 项 | 原因 | 处置 |
|---|---|---|
| RowwiseScaledMM / ScaledGroupMM（fp8×fp8 GEMM） | **硬件限制**：Mars 硬件不支持 fp8×fp8 GEMM（上游 sm90 专用路径） | `!USE_HPCC` 门控，运行时干净报错 |
| GroupMM bf16 fast path | **SDK 能力缺口**：hctlassContiguousGroupedGemm 不支持 bf16×bf16；cutlass 4.x red.gpu PTX 被 htcc 拒绝 | fallback 数值正确（性能降级）；已提 SDK 需求 |
| AsyncMM（async_input_mm 等） | **架构限制**：深绑 sm90 TMA warp-specialized；hccl 缺 chunk-signal/wait 原语 | USE_HPCC 排除 + stub 保 schema |
| TMA 描述符路径（inductor static_launcher case 'M'，CUtensorMap） | **架构限制**：CUtensorMap 为 CUDA 12+/sm90 TMA 驱动类型，CUDA 11.6 兼容运行时无（2.14 新增门控） | `!defined(USE_HPCC)` 门控 + 调用点干净报错 |
| special.i1 / i1e CUDA Half/BFloat16 | **上游潜在缺陷**（ACL-12239，chebyshev 系数仅 float/double）+ jiterator hpcc 下关闭 | 干净报错 `not implemented`，schema 保持；float/double 与 CPU 全 dtype 正常（CA-1 14/14 含此项断言） |
| jiterator（NVRTC JIT） | 平台差异：hpcc 下 `AT_USE_JITERATOR()=false` | special 走传统 gpu_kernel 路径（功能正常） |
| torch.ao 量化算子矩阵（quantized conv/linear 等） | v7 路径保留（cudnn v7 via cu-bridge）但**未纳入本分支真机验证口径** | 随基线；口径外如实标注 |

## ⏳ 初判不支持（待深挖，不计入分母）

- 无（本版本口径内无初判项；历史「初判缺口」均已定论——int4mm 已转支持，
  fp8/AsyncMM 已定性为硬件/架构限制）。

## 覆盖率结论

- 验证口径内算子矩阵（13 精度项 + where 4 项）：**全部通过**
  （支持 + 转支持 = 口径内 100%）。
- 口径外（上游全量 aten 面、torch.ao 量化矩阵、sm90 级特性、2.13 G2 445
  深度套件）：不计入、如实标注。
