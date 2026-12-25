# mars/tests/ — 移植验证测试代码（可复现）

> 一键运行；依赖与运行条件见各文件头与本说明。真卡实测数据同步到
> ../AGENTS.md §6 验证状态；覆盖率总结见 ../reports/。

## 运行条件

- 已安装 pytorch-mars wheel（构建 venv 或测试 venv 内），且 **`HPCC_PATH` 已
  设置**（部署契约：未设置则 CPU 回退，结果不得当作 GPU 验证）。
- `CUDA_VISIBLE_DEVICES` 控制可见 GPU（默认期望 2 卡可见；functional_test
  的 device_count 检查断言恰为 2，dist_test 要求可见数 ≥ nproc_per_node）。
- 分布式测试需双卡（或设置可见 GPU 数 ≥ nproc_per_node）。
- 判读以 GPU vs CPU 参考对照为准；不得以上游 docstring 期望为断言。

## 测试脚本

| 脚本 | 运行 | 期望 | 覆盖 |
|---|---|---|---|
| `functional_test.py` | `python functional_test.py 2.14.0a0` | 27/27 | 冒烟/版本元数据 5、torch.where 位精确 4、算子精度 13（11 GPU vs CPU 对照 + 2 fp16 抽查）、训练循环 2、checkpoint 位精确 2、autocast 1 |
| `dist_test.py` | `torchrun --nproc_per_node=2 dist_test.py` | 5/5 | hccl 后端 init、all_reduce、all_gather、broadcast、双卡训练参数同步 |

实跑记录（2026-12-25 远程实跑，Mars GPU 双卡，HTHPCC 3.10.2.6）：
functional **27/27 PASS**、dist **5/5 PASS**（每 rank 5 项）；实跑命令与
结果见 ../AGENTS.md §6。

## 参数说明

- `functional_test.py <版本>`：版本参数用于版本段断言（本分支传 `2.14.0a0`，
  对应 wheel `torch-2.14.0a0+torch2.14.0a0.hpcc3.10.2.6-...whl`）；脚本内
  版本段检查兼容 `+mars<SDK>`（旧标识，2.0–2.13）与 `hpcc<SDK>` token
  （新标识；wheel 本地段经 PEP 427/440 归一化为点号式，故按 token 匹配而
  非分隔符，双口径见 AGENTS.md §1）。
- `dist_test.py`：进程数由 torchrun `--nproc_per_node` 控制（脚本内按 rank
  分卡）。

## 已知运行现象

- 共享 GPU 争用时驱动 `htccCreateQueueBlock ioctl timeout` 重试后自愈——
  记录后继续，不判失败。

## 口径说明（与 2.13 分支的差异）

- 本分支验证口径 = 功能 / 分布式 / CA-1 冒烟 / wheel 自检；**2.14 未重跑
  2.13 的 G2 445 / G3 152 深度套件**，故 2.13 的 `accuracy_test.py` /
  `stability_test.py`（G2 算子精度矩阵 / 运行稳定性）不随本分支分发
  （避免孤儿脚本；G2 口径与脚本见 2.13 分支）。
- CA-1 冒烟（ca1-smoke.py，14/14）与 CA-1 wheel 自检（verify_wheel.py，
  参数化后全过）为会话级脚本，未随仓分发；结论以远程实跑为证（见
  ../AGENTS.md §6）。

## 回归门禁

版本发布前跑本目录全量 + 所有「支持/转支持」项专项回归（mars-hpcc-github
§6A.16）；结果入 ../reports/，失败不得发布。
