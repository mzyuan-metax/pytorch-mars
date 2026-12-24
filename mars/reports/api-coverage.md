# 函数 API 覆盖清单（api-coverage）— pytorch-mars main 分支

> 四态口径同 ops-coverage.md。本清单对应 main 分支真机验证
> （测试代码与用法见 ../tests/）。

**结论：验证口径内 46/46 通过，支持率 100%**——功能测试 27/27
（functional_test.py）+ 分布式 5/5（dist_test.py，hccl torchrun 双卡）+
CA-1 冒烟 14/14（含 i1/i1e 干净报错断言）；另 CA-1 wheel 自检全过
（verify_wheel.py 参数化后：文件名/METADATA/WHEEL 标签/version.py 字段）。
Mars GPU 双卡真机，2026-12-24/25 远程实跑（见 AGENTS.md §6）。

## ✅ 支持（真卡实测）

### 功能测试 — 27/27（functional_test.py）

| 面 | 项数 | 结果 | 内容口径 |
|---|---|---|---|
| 冒烟 / 版本元数据（CA-1 类） | 5 | 5/5 | torch.\_\_version\_\_ 版本段、CUDA 11.6 接口、双卡在位、mars 版本段（PEP 427/440 归一化口径） |
| torch.where P0 回归类 | 4 | 4/4 | 标量/大 n/负值探针位精确（GPU vs CPU） |
| 算子精度 | 13 | 13/13 | GPU vs CPU 对照（fp32/fp16，TF32 关闭），见 ops-coverage.md |
| 训练循环 | 2 | 2/2 | loss 下降、无 NaN |
| checkpoint | 2 | 2/2 | 位精确往返 + 重载推理一致 |
| autocast | 1 | 1/1 | fp16 autocast 输出 dtype |

### 分布式 — 5/5（dist_test.py，hccl）

| 项 | 结果 | 说明 |
|---|---|---|
| 进程组 init（nccl 后端名 → hccl） | PASS | 传统 ProcessGroupNCCL 后端 |
| all_reduce（位精确整数和 / fp32 均值） | PASS | 每 rank 断言 |
| all_gather | PASS | 2-rank |
| broadcast | PASS | rank0 → 全体 |
| 双卡训练参数同步 | PASS | 梯度 all_reduce 平均后参数全等 |

### CA-1 冒烟 — 14/14

- 版本/设备/后端元数据冒烟全过；**special.i1/i1e CUDA Half/BFloat16 干净报错
  断言在案**（ACL-12239 既有处置，schema 保持）。
- CA-1 wheel 自检（verify_wheel.py，参数化后）全过：wheel 文件名、METADATA
  Name/Version、dist-info、WHEEL 标签、torch/version.py 字段（cuda=11.6 等）。

## ❌ 不支持（原因具体）

| 项 | 原因 | 处置 |
|---|---|---|
| fp8 GEMM 家族（`_scaled_mm` fp8 路径等） | Mars 硬件不支持 fp8×fp8 GEMM（上游 sm90 专用） | `!USE_HPCC` 门控，运行时干净报错 |
| AsyncMM 家族（对称内存异步算子） | sm90 TMA warp-specialized 架构不匹配；hccl 缺 chunk-signal/wait 原语 | USE_HPCC 排除 + stub 保 schema（决策：接受文档化缺口） |
| torchcomms / nccl2 新后端、symm_mem 子集 | hcclConfig_v21400 缺 2.27+ 字段；hccl 缺设备侧信号原语与弹性 API；symm_mem 驱动 API 句柄流 hcpti 不提供 | nccl2 分支 `!USE_HPCC` 编译门控；symm_mem 干净降级；**传统 ProcessGroupNCCL 后端可用**（分布式 5/5） |
| SDMA 快速路径（hcclAllReduceExt 类） | 未移植到 nccl2 新后端结构（main 新增，性能面） | 后续迭代项（KNOWN-ISSUES A.10）；标准集合路径功能正确 |
| torch.compile / AOTInductor 完整面 | triton 生态包未随核心 wheel 分发 | eager 主路径不受影响；口径外如实标注 |
| special.i1 / i1e CUDA Half/BFloat16 | 上游潜在缺陷 ACL-12239 + jiterator 关闭 | 干净报错（CA-1 冒烟断言在案） |

## ⏳ 初判不支持（待深挖）

- 无。

## 覆盖率结论

验证口径内（功能 27 + 分布式 5 + CA-1 冒烟 14）：**46/46，支持率 100%**；
不支持项均为硬件/架构/SDK/上游缺陷/移植范围定性项（原因见上表），不计入
口径内分母。覆盖率总结同步至 README「功能」节（两版一致）。