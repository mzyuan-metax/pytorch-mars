# mars/tests/ — 移植验证测试代码（可复现）

> 一键运行；依赖与运行条件见各文件头与本说明。真卡实测数据同步到
> ../AGENTS.md §6 验证状态；覆盖率总结见 ../reports/。
> 本目录测试代码自 2.13 分支拷入，版本基准参数按 main 线（上游 main
> 2.17.0a0 基线）更新。

## 运行条件

- 已安装 pytorch-mars wheel（main 线：`torch-2.17.0a0+torch2.17.0a0.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl`），
  且 **`HPCC_PATH` 已设置**（部署契约：未设置则 CPU 回退，结果不得当作 GPU 验证）。
- 运行于构建/测试 venv（conda 3.12 + venv 隔离口径，见 ../ENV.md）。
- `CUDA_VISIBLE_DEVICES` 控制可见 GPU（默认双卡；device_count 断言与
  torchrun 分卡按可见数）。
- 分布式测试需双卡（或设置可见 GPU 数 ≥ nproc_per_node）。
- 判读以 GPU vs CPU 参考对照为准；不得以上游 docstring 期望为断言。

## 测试脚本

| 脚本 | 运行 | 期望 | 覆盖 |
|---|---|---|---|
| `functional_test.py` | `python functional_test.py 2.17.0a0` | 全 PASS（退出码 0） | 版本/CUDA 元数据（CA-1 冒烟类）、torch.where P0 位精确回归类、算子精度（GPU vs CPU，fp32/fp16）、训练循环、checkpoint 位精确、autocast |
| `dist_test.py` | `torchrun --nproc_per_node=2 dist_test.py` | 全 PASS | hccl 后端 init、all_reduce（位精确/均值）、all_gather、broadcast、双卡训练参数同步 |

## 实跑记录（真卡）

- **2026-12-25 远程实跑**（Mars GPU 双卡，HTHPCC 3.10.2.6）：
  `functional_test.py` **27/27 PASS**、`dist_test.py` **5/5 PASS**（每 rank）；
  远程实跑命令与结果记录见 ../AGENTS.md §6。
- 本会话未对 main 版 runner 做本地复跑（真卡为远程离线机）；runner 与
  宣称结论的一致性按 mars-hpcc-github §5A runner 可复现门禁维护：远程
  实跑命令即上表命令，结果判读以 VERDICT 行为准。

## 参数说明

- `functional_test.py <版本>`：版本参数用于版本段断言（main 线传 `2.17.0a0`，
  对应 wheel 本地段 `+torch2.17.0a0.hpcc3.10.2.6`）；脚本内 mars 版本段检查
  兼容三种本地段：`+mars<SDK>`（旧标识，2.0–2.15 线）、`-hpcc<SDK>`（连字
  符式新标识）、`+torch<ver>.hpcc<SDK>`（main 线 PEP 427/440 归一化点号式）。
- `dist_test.py`：进程数由 torchrun `--nproc_per_node` 控制（脚本内按 rank
  分卡）；后端优先 nccl（cu-bridge 映射到 hccl），回退 hccl 注册名。

## 已知运行现象

- 共享 GPU 争用时驱动 `htccCreateQueueBlock ioctl timeout` 重试后自愈——
  记录后继续，不判失败。

## 回归门禁

版本发布前跑本目录全量 + 所有「支持/转支持」项专项回归（mars-hpcc-github
§6A.16）；结果入 ../reports/，失败不得发布。