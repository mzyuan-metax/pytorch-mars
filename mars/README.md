# mars/ 目录总说明

本目录存放 pytorch-mars 移植项目的全部新增文件（上游源码树保持原始结构，
移植新增内容一律入本目录）。

## 子目录与文件职责

| 路径 | 职责 |
|---|---|
| `README.md` | 本文件：目录用途与维护说明 |
| `QUICK_START.md` | 快速上手：详细编译 / 验证 / 运行步骤（根目录 README 对应三节只留代码块） |
| `ENV.md` | 离线真机环境快照：SDK / 驱动 / 工具链 / 环境变量 / wheelhouse（不含内网地址与凭据） |
| `PERF.md` | 性能基准与优化台账：对照口径、实测绝对值、平台特性优化项 |
| `PROMPT.md` | 完整提示词（根目录 README「提示词」节的完整版与约束；结构化文档，非技能） |
| `DEPS.md` | 依赖清单（C++/混合项目口径：依赖 + 版本 + 说明，单一事实源） |
| `README.orig.md` | 上游 README 备份（官方 PyTorch README，防覆盖丢失） |
| `docs/` | 项目文档：逐项支持/不支持清单、`PORT-HISTORY.md`（版本移植记录 + 转支持记录）、`KNOWN-ISSUES.md`（已知问题与规避）、`PORT-DIFF.md`（相对上游差异）、`UPSTREAM-TRACK.md`（上游同步追踪） |
| `reports/` | 测试报告与覆盖率清单（`ops-coverage.md` 算子、`api-coverage.md` 函数 API；四态：支持 / 不支持 / 初判不支持 / 转支持） |
| `tests/` | 移植验证测试代码（可复现：functional / dist） |
| `scripts/` | 构建 / 依赖安装 / 打包脚本（`install_deps.sh` 离线感知、`build.sh` 构建包装含产物门禁） |
| `samples/` | Demo 案例（一案例一文件夹：libtorch_demo、cpp_extension_cuda_demo 及 bert/dlrm/resnet50/yolov5/LanguageModeling 等；总述见 `samples/README.md`） |
| `benchmarks/` | 性能基准脚本与原始结果数据（当前状态见其 README） |

## 与根目录 README / AGENTS.md 的分工

- **根目录 `README.md`**：仓库主入口（十节结构），放重要内容与可复制命令；
  不含 SDK 版本号、GPU 型号、逐项测试数据。
- **根目录 `AGENTS.md`**：约束、条件、过程描述的标准载体——构建细节、已知坑、
  验证数据、已知限制、mars 版本标识（仓内唯一载体）。
- **本目录**：可复现的测试代码、逐项清单、环境事实、历史追溯。

## 维护技能（本地技能，不随仓库推送）

本目录结构与内容规范由 `mars-hpcc-github` 技能维护（mars/ 目录规范、测试报告
四态与转支持机制）；构建与真卡验证流程见 `mars-hpcc-offline-build`；本项目
移植方法论见 `mars-hpcc-torch`；命名迁移工具见 `mars-hpcc-convert`；推送前
审计门禁见 `mars-hpcc-audit`。