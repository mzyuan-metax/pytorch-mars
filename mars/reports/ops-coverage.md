# 算子覆盖清单（ops-coverage）— pytorch-mars main 分支

> 四态口径（mars-hpcc-github §5A）：✅ 支持（真卡实测通过）/ ❌ 不支持（原因具体）/
> ⏳ 初判不支持（待深挖，不计入分母）/ ⬆️ 转支持（原初判不支持，经适配转支持）。
> 覆盖率 =（支持 + 转支持）/（支持 + 转支持 + 不支持），仅统计**本分支验证口径内**
> 的算子面；上游全量 aten 算子面（2000+）未逐一实测，如实标注。

**本分支口径**（main，上游 main 2.17.0a0 基线）：functional_test.py 算子精度项
（GPU vs CPU 对照，TF32 关闭，fp32/fp16）+ torch.where P0 位精确回归类 +
CA-1 冒烟。验证环境：Mars GPU 双卡真机（离线）；2026-12-24/25 远程实跑
（功能 27/27 + 分布式 5/5 + CA-1 冒烟 14/14，见 AGENTS.md §6）。

## ✅ 支持（真卡实测）

| 算子/特性 | 说明 | 验证方式/结果 |
|---|---|---|
| 算子精度矩阵 13/13 | add/matmul/conv2d/softmax/layer_norm/sum/mean/cat/embedding/relu/silu（fp32）+ matmul_fp16/softmax_fp16（GPU fp16 vs CPU fp32 参考） | functional_test.py GPU vs CPU 对照，同一输入双端消费，TF32 关闭 |
| torch.where P0 回归类 4/4 | 标量/大 n/负值探针，位精确（GPU vs CPU torch.equal） | functional_test.py（launcher 分派语义回归类，2.13 P0 教训固化） |
| layer_norm / group_norm（标准路径） | param_t≠T 实例化编译期门控走标准 kernel，功能不受影响（KNOWN-ISSUES A.11） | layer_norm 精度项 PASS（fp32/fp16 autocast 面） |
| autocast（fp16） | `torch.amp.autocast("cuda", ...)` 输出 dtype 正确 | functional_test autocast 项 |
| 训练循环 / checkpoint 往返 | loss 下降无 NaN / 位精确往返 + 重载推理一致 | functional_test 训练循环与 checkpoint 项 |

## ⬆️ 转支持

| 项 | 初判 | 转支持 | 记录 |
|---|---|---|---|
| （本分支口径内无） | — | — | int4mm 转支持记录见 2.13 分支（docs/PORT-HISTORY.md 转支持记录，历史口径） |

## ❌ 不支持（原因具体）

| 项 | 原因 | 处置 |
|---|---|---|
| RowwiseScaledMM / ScaledGroupMM（fp8×fp8 GEMM） | **硬件限制**：Mars 硬件不支持 fp8×fp8 GEMM（上游 sm90 专用路径） | `!USE_HPCC` 门控，运行时干净报错 |
| GroupMM bf16 fast path | **SDK 能力缺口**：hctlass fast path 不支持 bf16×bf16；cutlass 4.x red.gpu PTX 被 htcc 拒绝 | fallback 数值正确（性能降级）；已提 SDK 需求 |
| AsyncMM（async_input_mm 等） | **架构限制**：深绑 sm90 TMA warp-specialized；hccl 缺 chunk-signal/wait 原语 | USE_HPCC 排除 + stub 保 schema |
| special.i1 / i1e CUDA Half/BFloat16 | **上游潜在缺陷**（ACL-12239，chebyshev 系数仅 float/double）+ jiterator hpcc 下关闭 | 干净报错 `not implemented`，schema 保持；CA-1 冒烟 14/14 含此项断言 |
| jiterator（NVRTC JIT） | 平台差异：hpcc 下 `AT_USE_JITERATOR()=false` | special 走传统 gpu_kernel 路径（功能正常） |
| torch.ao 量化算子矩阵（quantized conv/linear 等） | **未纳入本分支验证口径**（随基线保留） | 口径外如实标注 |

## ⏳ 初判不支持（待深挖，不计入分母）

- 无（本分支口径内无初判项；历史「初判缺口」均已定论——int4mm 已在 2.13 线
  转支持，fp8/AsyncMM 已定性为硬件/架构限制）。

## 覆盖率结论

- 验证口径内算子面（精度矩阵 13 项 + where 位精确 4 项 + layer_norm/group_norm
  标准路径 + 训练/checkpoint/autocast 关联项）：**全部通过**（口径内 100%）。
- 口径外（上游全量 aten 面、torch.ao 量化矩阵、sm90 级特性）：不计入、如实标注。
- 不支持项均为硬件/架构/SDK/上游缺陷定性项（原因见上表）。