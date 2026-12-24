# 算子覆盖清单（ops-coverage）— pytorch-mars 2.6

> 四态口径（mars-hpcc-github §5A）：✅ 支持（真卡实测通过）/ ❌ 不支持（原因具体）/
> ⏳ 初判不支持（待深挖，不计入分母）/ ⬆️ 转支持（原初判不支持，经适配转支持）。
> 覆盖率 =（支持 + 转支持）/（支持 + 转支持 + 不支持），仅统计**本版本验证口径内**
> 的算子面；上游全量 aten 算子面（2000+）未逐一实测，如实标注。

**本版本口径**：功能测试算子精度矩阵（13 项 × fp32/fp16）+ torch.where P0。
验证环境：Mars GPU 双卡真机（离线），2026-12-18 验证轮。

## ✅ 支持（真卡实测）

| 算子/特性 | 说明 | 验证方式/结果 |
|---|---|---|
| add / matmul / conv2d / softmax / layer_norm / reduce / cat / embedding / relu / silu（13 精度项） | fp32/fp16 双 dtype | functional_test 算子精度项 GPU vs CPU 对照，全过（TF32 关闭保公平） |
| torch.where | P0 位精确（GPU vs CPU 位级一致） | functional_test 4 用例 |
| autocast（fp16/bf16） | `torch.autocast("cuda", ...)` | functional_test autocast_fp16_out + 算子矩阵 fp16 项 |
| 训练循环 / checkpoint 往返 | loss 下降无 NaN / 位精确往返 | functional_test 训练 2 项 + checkpoint 2 项 |

## ⬆️ 转支持

- 无（本分支验证口径内无转支持项）。

## ❌ 不支持（原因具体）

| 项 | 原因 | 处置 |
|---|---|---|
| special.i1 / i1e CUDA Half/BFloat16 | **上游潜在缺陷**（ACL-12239，chebyshev 系数仅 float/double）+ jiterator hpcc 下关闭 | 干净报错（schema 保持）；float/double 与 CPU 端全 dtype 正常 |
| jiterator（NVRTC JIT） | 平台差异：hpcc 下 `AT_USE_JITERATOR()=false` | special 走传统 gpu_kernel 路径（功能正常） |
| GroupMM bf16 fast path | **SDK 能力缺口**：hctlassContiguousGroupedGemm 不支持 bf16×bf16；cutlass 4.x red.gpu PTX 被 htcc 拒绝 | fallback 数值正确（性能降级）；已提 SDK 需求 |
| torch.compile / AOTInductor 完整面 | triton 生态包未随核心 wheel 分发 | eager 主路径不受影响；口径外如实标注 |

## ⏳ 初判不支持（待深挖，不计入分母）

- 无。

## 覆盖率结论

- 验证口径内算子矩阵（13 精度项 × fp32/fp16 + torch.where 位精确）：**全部通过**
  （支持 = 口径内 100%）。
- 口径外（上游全量 aten 面、sm90 级特性）：不计入、如实标注。