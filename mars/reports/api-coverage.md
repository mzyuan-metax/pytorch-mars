# 函数 API 覆盖清单（api-coverage）— pytorch-mars 2.14

> 四态口径同 ops-coverage.md。本清单对应功能测试 / 分布式测试 / CA-1 冒烟
> 三套真机验证（功能与分布式测试代码见 ../tests/，一键可复现；CA-1 冒烟为
> 会话级脚本 ca1-smoke.py，未随仓分发，结论以远程实跑为证）。

**结论：46/46 通过，支持率 100%（验证口径内）**——功能 27/27 + 分布式 5/5 +
CA-1 冒烟 14/14（Mars GPU 双卡真机，2026-12-25 远程实跑；wheel
`torch-2.14.0a0+torch2.14.0a0.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl`，
329,830,077 B，sha256 `d753f015…c6f` 全值见 AGENTS.md §6）。

## ✅ 支持（真卡实测）

### 功能测试（functional_test.py 2.14.0a0）— 27/27

| 分组 | 项数 | 内容 |
|---|---|---|
| smoke / 版本元数据 | 5 | `torch.__version__` 版本段、`torch.version.cuda`=11.6（cu-bridge 呈现）、cudnn 版本面、双卡枚举、基础 CUDA 张量 |
| torch.where P0 | 4 | 位精确（GPU vs CPU 位级一致；2.13 分派语义修复回归） |
| 算子精度 | 13 | 11 个 GPU vs CPU 对照项（add/matmul/conv2d/softmax/layer_norm/sum_reduce/mean_reduce/cat/embedding/relu/silu）+ 2 个 fp16 抽查项（matmul_fp16/softmax_fp16，CPU fp32 参考） |
| 训练循环 | 2 | loss 下降、无 NaN |
| checkpoint | 2 | 位精确往返（save/load 一致） |
| autocast | 1 | fp16 autocast 输出 |

### 分布式测试（dist_test.py，torchrun --nproc_per_node=2）— 5/5

| 项 | 内容 |
|---|---|
| hccl 后端 init | 进程组初始化（传统 ProcessGroupNCCL 后端 → hccl） |
| all_reduce | 数值正确 |
| all_gather | 数值正确 |
| broadcast | 数值正确 |
| 双卡训练参数同步 | 参数一致性 |

### CA-1 冒烟（ca1-smoke.py，会话级脚本）— 14/14

| 项 | 内容 |
|---|---|
| special.i0 / i0e | 全 dtype 正常 + GPU↔CPU 一致 |
| special.i1 / i1e | float/double 正常；CUDA Half/BFloat16 干净报错 `not implemented`（ACL-12239 既有处置，schema 保持）——**报错行为本身即断言项** |

## ❌ 不支持（原因具体）

| 项 | 原因 | 处置 |
|---|---|---|
| torchcomms/nccl2 新后端（2.14 上游分布式重构） | hccl 缺新后端引用的 NCCL 2.27+/2.28+/2.29+ API 与 config 字段（hcclConfig_v21400 仅 11 字段） | `!defined(USE_HPCC)` 门控或映射 hccl 对应物；默认 ProcessGroupNCCL 后端不受影响（分布式 5/5） |
| symm_mem NCCL/CUDA 后端子集（2.13 适配层继承） | hccl 缺设备侧信号原语 / 驱动 API 句柄流与 hcpti 不兼容 | stub / 干净降级 |
| TMA 描述符路径（inductor static_launcher，CUtensorMap） | CUDA 11.6 兼容运行时无 sm90 TMA 驱动类型 | `!defined(USE_HPCC)` 门控 + 调用点干净报错 |
| torch.compile / AOTInductor 完整面 | triton 生态包未随核心 wheel 分发 | eager 主路径不受影响；口径外如实标注 |

## ⏳ 初判不支持（待深挖）

- 无。

## 覆盖率结论

验证口径内（功能 + 分布式 + CA-1）：**46/46，支持率 100%**；不支持项均为
SDK/硬件/架构/上游缺陷定性项（原因见上表），不计入口径内分母。
