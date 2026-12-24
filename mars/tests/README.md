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
| `functional_test.py` | `python functional_test.py 2.13.0` | 全 PASS（退出码 0） | 版本/CUDA 元数据、torch.where P0 位精确回归、算子精度、训练循环、checkpoint 位精确、autocast |
| `dist_test.py` | `torchrun --nproc_per_node=2 dist_test.py` | 全 PASS | hccl 后端 init、all_reduce、all_gather、broadcast、双卡训练参数同步 |
| `accuracy_test.py` | `python accuracy_test.py --report report.json` | 无 FAIL（退出码 0） | G2 算子精度矩阵：GPU vs CPU 逐算子对照（容差分级） |
| `stability_test.py` | `python stability_test.py --report stability.json` | 无 FAIL（退出码 0） | G2 运行稳定性：大 tensor 压力、连续迭代 NaN/Inf、显存泄漏粗检、双卡并行、分布式冒烟 |

## 参数说明

- `functional_test.py <版本>`：版本参数用于版本段断言（本分支传 `2.13.0`，
  对应 wheel `2.13.0+mars3.10.2.6`）；脚本内版本段检查兼容 `+mars<SDK>`
  （旧标识）与 `-hpcc<SDK>`（新标识）两种本地段。
- `dist_test.py`：进程数由 torchrun `--nproc_per_node` 控制（脚本内按 rank
  分卡）。
- `accuracy_test.py`：`--suite`（elementwise/reduction/matmul/conv/norm/
  activation 等分片，默认 all）、`--dtypes`（默认 fp32,fp16,bf16；fp64 仅
  冒烟）、`--shapes`（S/M 档，L 加压）、`--only-cases`/`--exclude-cases`、
  `--report`（JSON 输出）、`--selftest`（纯容差/shape 逻辑离线自检）。
  退出码：0=无 FAIL；1=存在 FAIL；2=环境/工具错误。
- `stability_test.py`：`--mode`（分片或 all）、`--iters`（连续迭代步数，
  默认 1000）、`--matmul-size`（大 matmul 边长，默认 8192）、
  `--mem-threshold-mb`（显存增长阈值）、`--report`。

## G2 算子精度矩阵口径（accuracy_test.py）

- **对照方法**：GPU（`torch.device("cuda")`，USE_HPCC 由 `HPCC_PATH` 触发）
  vs CPU 参考逐算子对比；TF32 关闭保公平；NaN/Inf 模式必须一致，有限部分
  按容差分级 `|a−b| ≤ atol + rtol·|b|`（b=CPU 参考）。
- **容差分级**：T1 elementwise/激活/取数拷贝；T1e 超越函数；T2 归约/matmul
  （× scale(N)）；T3 conv（× scale(R)）；T4 索引/排序/取数（整型精确一致
  torch.equal）；fp64 为 CPU 基准、GPU 仅冒烟（FAIL→WARN）。
- **本分支实测（2.13 G2，2026-12-16）**：450 测量点 = **445 PASS / 0 FAIL /
  3 SKIP / 2 WARN**；int4mm 家族另计 24/24（转支持，CPU 参考为 ground truth）。

## 已知运行现象

- 共享 GPU 争用时驱动 `htccCreateQueueBlock ioctl timeout` 重试后自愈——
  记录后继续，不判失败。

## 回归门禁

版本发布前跑本目录全量 + 所有「支持/转支持」项专项回归（mars-hpcc-github
§6A.16）；结果入 ../reports/，失败不得发布。