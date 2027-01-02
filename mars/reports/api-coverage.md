# 函数 API 覆盖清单（api-coverage）— pytorch-mars 2.15

> **2.16 线状态：待真机验证**——本清单为 2.15 线真机基线
> （r27，2026-12-19）；2.16 线代码移植完成，构建与真机验证待真机环境
> 可用后执行，验证后按四态口径刷新本清单。


> 四态口径同 ops-coverage.md。本清单对应功能测试 / 分布式测试 / CA-1 冒烟
> 三套真机验证（测试代码见 ../tests/，一键可复现）。

**结论：46/46 通过，支持率 100%（验证口径内）**——功能 27/27 + 分布式 5/5 +
CA-1 冒烟 14/14（Mars GPU 双卡真机，r27 wheel，2026-12-19）。

## ✅ 支持（真卡实测）

### 功能测试（functional_test.py 2.15.0）— 27/27

| 分组 | 项数 | 内容 |
|---|---|---|
| smoke / 版本元数据 | 5 | `torch.__version__` 版本段、`torch.version.cuda`=11.6（cu-bridge 呈现）、cudnn 版本面、双卡枚举、基础 CUDA 张量 |
| torch.where P0 | 4 | 位精确（GPU vs CPU 位级一致；分派语义修复回归） |
| 算子精度 | 13 | add/matmul/conv2d/softmax/layer_norm/reduce/cat/embedding/relu/silu × fp32/fp16（GPU vs CPU，容差分级） |
| 训练循环 | 2 | loss 下降、无 NaN |
| checkpoint | 2 | 位精确往返（save/load 一致） |
| autocast | 1 | fp16 autocast 输出 |

### 分布式测试（dist_test.py，torchrun --nproc_per_node=2）— 5/5

| 项 | 内容 |
|---|---|
| hccl 后端 init | 进程组初始化（传统 ProcessGroupNCCL 后端 → hccl） |
| all_reduce | sum/mean 位精确 |
| all_gather | 位精确 |
| broadcast | 位精确 |
| 双卡训练参数同步 | 参数一致性 |

### CA-1 冒烟（ca1-smoke-2.15.py）— 14/14

| 项 | 内容 |
|---|---|
| special.i0 / i0e | 全 dtype 正常 + GPU↔CPU 一致 |
| special.i1 / i1e | float/double 正常；CUDA Half/BFloat16 干净报错 `not implemented`（ACL-12239 处置，schema 保持）——**报错行为本身即断言项** |

## ❌ 不支持（原因具体）

| 项 | 原因 | 处置 |
|---|---|---|
| torchcomms/nccl2 新后端（opt-in） | hcclConfig_v21400 缺 2.27+ 字段、设备侧信号原语缺失 | `!USE_HPCC` 编译排除；默认路径不受影响 |
| symm_mem NCCL 后端 | hccl 缺 WaitSignal/PutSignal | stub（NCCL_HAS_SYMMEM_* 不定义） |
| symm_mem CUDA 后端 | 2.15 驱动 API 句柄流与 hcpti 不兼容 | make_peer_alloc_info 干净降级 |
| torch.compile / AOTInductor 完整面 | triton 生态包未随核心 wheel 分发 | eager 主路径不受影响；口径外如实标注 |

## ⏳ 初判不支持（待深挖）

- 无。

## 覆盖率结论

验证口径内（功能 + 分布式 + CA-1）：**46/46，支持率 100%**；不支持项均为
SDK/硬件/架构/上游缺陷定性项（原因见上表），不计入口径内分母。
