# 函数 API 覆盖清单（api-coverage）— pytorch-mars 2.10

> 四态口径同 ops-coverage.md。本清单对应功能测试 / 分布式测试两套真机验证
> （测试代码见 ../tests/，一键可复现）。

**结论：32/32 通过，支持率 100%（验证口径内）**——功能 27/27 + 分布式 5/5
（Mars GPU 双卡真机，2026-12-17 wheel）。

## ✅ 支持（真卡实测）

### 功能测试（functional_test.py 2.10.0）— 27/27

| 分组 | 项数 | 内容 |
|---|---|---|
| smoke / 版本元数据 | 5 | `torch.__version__` 版本段、`torch.version.cuda`=11.6（cu-bridge 呈现）、cudnn 版本面、双卡枚举、基础 CUDA 张量 |
| torch.where P0 | 4 | 位精确（GPU vs CPU 位级一致） |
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

## ❌ 不支持（原因具体）

| 项 | 原因 | 处置 |
|---|---|---|
| torch.compile / AOTInductor 完整面 | triton 生态包未随核心 wheel 分发 | eager 主路径不受影响；口径外如实标注 |

## ⏳ 初判不支持（待深挖）

- 无。

## 覆盖率结论

验证口径内（功能 + 分布式）：**32/32，支持率 100%**；不支持项均为
硬件/SDK/架构/生态定性项（原因见上表与 ops-coverage.md），不计入口径内分母。