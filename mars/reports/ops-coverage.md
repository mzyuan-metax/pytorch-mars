# 算子覆盖清单（ops-coverage）— pytorch-mars 2.0

> 四态口径（mars-hpcc-github §5A）：✅ 支持（真卡实测通过）/ ❌ 不支持（原因具体）/
> ⏳ 初判不支持（待深挖，不计入分母）/ ⬆️ 转支持（原初判不支持，经适配转支持）。
> 覆盖率 =（支持 + 转支持）/（支持 + 转支持 + 不支持），仅统计**本版本验证口径内**
> 的算子面；上游全量 aten 算子面（2000+）未逐一实测，如实标注。

**本版本口径**：功能测试算子精度矩阵（13 项 × fp32/fp16）+ torch.where P0 +
test_cuda_hpcc 套件（141 项通过；已知失败清单为 2.0 时代口径，见下）。
验证环境：Mars GPU 双卡真机（离线），2026-12-17 验证轮。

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
| MHA-BLAS flashattention 后端（`_scaled_dot_product_mha_blas_cuda`） | **SDK 能力缺口**：依赖的 flashattention 符号由旧版 hcblas 库提供，HTHPCC 3.10.2.6 libhcblas 未导出（nm 实证=0） | 算子注册与 schema 保持、运行时干净报错；请用 `torch.nn.functional.scaled_dot_product_attention` 或 math/mem-efficient 路径 |
| torch.compile / AOTInductor 完整面 | triton 生态包未随核心 wheel 分发 | eager 主路径不受影响；口径外如实标注 |

### 已知失败清单（2.0 时代口径）

test_cuda_hpcc 套件 141 项通过；同轮 runtest 已知失败类目（明细见
`legacy/test_report/runtest/failed_*.csv`）：cuFFT（complex32/64 部分用例）、
jiterator 非连续样本、linalg cholesky backward、ctc_loss（上游 Jira
ACL-11417）、tf32 conv、bessel j1 float64（32-bit 寻址）。

> 上述失败清单为 **2.0 时代口径**；2.4+ 分支未复现同面失败。版本相关的
> 其他已知项（special.i1/i1e CUDA Half/BFloat16、jiterator、GroupMM bf16
> fast path 等，均标注 2.6+ 影响版本）见 docs/KNOWN-ISSUES.md。

## ⏳ 初判不支持（待深挖，不计入分母）

- 无。

## 覆盖率结论

- 验证口径内算子矩阵（13 精度项 × fp32/fp16 + torch.where 位精确）：**全部通过**
  （支持 = 口径内 100%）。
- test_cuda_hpcc 套件：**141 项通过**（已知失败清单见上，2.0 时代口径）。
- 口径外（上游全量 aten 面、sm90 级特性）：不计入、如实标注。