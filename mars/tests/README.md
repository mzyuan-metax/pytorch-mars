# mars/tests/ — 移植验证测试代码（可复现）

> 一键运行；依赖与运行条件见各文件头与本说明。真卡实测数据同步到
> ../AGENTS.md §6 验证状态；覆盖率总结见 ../reports/。

## 运行条件

- 已安装 pytorch-mars wheel，且 **`HPCC_PATH` 已设置**（部署契约：未设置则
  CPU 回退，结果不得当作 GPU 验证）。
- 分布式测试需双卡（或设置可见 GPU 数 ≥ nproc_per_node）。
- 判读以 GPU vs CPU 参考对照为准；不得以上游 docstring 期望为断言。

## 测试脚本

| 脚本 | 运行 | 期望 | 覆盖 |
|---|---|---|---|
| `functional_test.py` | `python functional_test.py 2.15.0` | 27/27 | 版本/CUDA 元数据、torch.where 位精确、13 算子精度项（fp32/fp16）、训练循环、checkpoint 位精确、autocast |
| `dist_test.py` | `torchrun --nproc_per_node=2 dist_test.py` | 5/5 | hccl 后端 init、all_reduce sum/mean、all_gather、broadcast、双卡训练参数同步 |
| `ca1-smoke-2.15.py` | `python ca1-smoke-2.15.py` | 14/14 | special.i0/i0e 全 dtype、i1/i1e float/double + CUDA Half/BFloat16 干净报错断言、GPU↔CPU 一致性 |

## 参数说明

- `functional_test.py <版本>`：版本参数用于版本段断言（如 `2.15.0`）；脚本内
  版本段检查兼容 `+mars<SDK>`（旧标识）与 `-hpcc<SDK>`（新标识）两种本地段。
- `dist_test.py`：进程数由 torchrun `--nproc_per_node` 控制（脚本内按 rank
  分卡）。

## 已知运行现象

- 共享 GPU 争用时驱动 `htccCreateQueueBlock ioctl timeout` 重试后自愈——
  记录后继续，不判失败。

## 回归门禁

版本发布前跑本目录全量 + 所有「支持/转支持」项专项回归（mars-hpcc-github
§6A.16）；结果入 ../reports/，失败不得发布。
