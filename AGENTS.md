# AGENTS.md — pytorch-mars（main 分支）

> 面向 AI agent 与开发者：本仓库是什么、如何编译与测试、迁移概要，以及实机关键坑。
> 本文件不含厂商源码细节与运维凭据。本文件是仓内 **mars 版本标识 / SDK 版本号**
> 的唯一载体（README 禁 SDK 版本号，mars-hpcc-github §5.2）。
> 上游 AI 政策见 [CLAUDE.md](CLAUDE.md) 与 [AI_POLICY.md](AI_POLICY.md)（上游文件，保留原位；
> 约束 GitHub 侧交互行为——本移植仓库的文档/构建约定以本文件为准）。

## 1. 仓库概述

- **项目**：PyTorch（上游官方 main 基线，commit `71957e488ba`，2026-12-24；版本文件
  `version.txt` = 2.17.0a0）。本分支基线提交 `203abb5471a`（"baseline(pytorch main):
  official main source tree"，子模块保持上游 pin gitlink）；Mars 适配自 `25ed82f08cc`
  起（"feat: adapt upstream main baseline to Mars HTHPCC"，含 6 个构建修复提交至
  `bd4cb2b9b02`）。
- **Mars 版本**：`torch2.17.0a0-hpcc3.10.2.6`（mars 版本标识新口径，连字符式——
  仓内唯一载体，§3/§5.2）。wheel 文件名/METADATA 本地段经 PEP 427/440 归一化为
  点号式 `+torch2.17.0a0.hpcc3.10.2.6`（双口径，见 §5.13 与 mars/docs/KNOWN-ISSUES.md B.11）。
  产物：`torch-2.17.0a0+torch2.17.0a0.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl`
  （346,532,310 B，sha256 `1021a2f0e037c60382213828a6d6fb6d8e473cc7fe2daf77c7ee60d1c216865d`）。
- **目标栈**：Mars HTHPCC（hpcc SDK 3.10.2.6），GPU 架构 `htcore1000`（`CUCC_TARGETS`
  口径）；cu-bridge 呈现 CUDA 11.6 接口（`torch.version.cuda` = 11.6，CUDA 兼容语义
  保留）；通信库 hccl。
- **迁移概要**：2.15 适配层三方合并（base=官方 v2.15.0 / ours=官方 main / theirs=2.15
  适配树）注入命名适配与 USE_HPCC 门控主体 + 构建链对齐（setup.py + tools/setup_helpers
  对接 cu-bridge cmake_hpcc）+ main 线新坑修复（nccl2 新后端结构门控、param_t 门控、
  kineto 世代对齐、SDMA 五设备键等，见 §5）。非重写。
- **分支布局**：`main`（本分支：上游 main 基线 + Mars 适配优化在此迭代，中英双版
  README + 全版本支持矩阵）+ 上游 tag 版本分支（`2.0`/`2.4`/`2.6`/`2.8`/`2.10`/`2.13`/
  `2.15` 已发布，tag `<版本>-mars3.10.2.6` 存量口径不回填；`2.14` 移植中）。
- **未发布**：本分支 wheel 已构建并真机验证，发布（tag/Release）安排另行。

## 2. 迁移规则与工具（固化在技能，本文件不赘列）

- **转换 CLI**：`mars-hpcc-convert` 技能（scan / apply / verify；边界感知命名转换）。
- **保护项规则**：`macademia`（官方测试变量）、`MX_SCALE`/`mxfp4` 类浮点术语、`mxn`
  矩阵术语、tokenizer 词表自然词不替换（完整表见技能 references）。
- **本项目方法论**：`mars-hpcc-torch` 技能（全流程 + 已知坑；main 线新坑已反哺，
  见 mars/docs/PORT-HISTORY.md「反哺去向」）。

## 3. 目录结构

- `aten/ c10/ torch/ caffe2/ tools/ test/` — 上游源码与测试（命名适配 + USE_HPCC 门控；
  上游原始结构不重组）
- `torch/hpcc_tools/accuracy/` — 算子精度记录/对拍工具（继承 2.15 适配层）
- `hpcc_tools/` — 构建入口包装（build_and_run.sh / env.sh；历史落位，先于 mars/ 规范）
- `benchmarks/hpcc_tools/` — 模型基准运行脚本（继承适配层；本分支未产出台账数据）
- `mars/` — 移植新增全部文件：README / QUICK_START（详细编译验证运行）/ ENV（真机环境
  快照）/ PERF + benchmarks（性能台账）/ PROMPT（完整提示词）/ DEPS（依赖单一事实源）/
  docs（PORT-HISTORY、KNOWN-ISSUES、PORT-DIFF、UPSTREAM-TRACK）/ reports（四态覆盖清单）/
  tests（可复现测试代码）/ scripts（构建与依赖安装）/ samples（Demo 案例）
- `README_PYTORCH.md` — 上游 README 保留（另有 `mars/README.orig.md` 备份）
- `mars/samples/` — Demo 案例（libtorch_demo、cpp_extension_cuda_demo；原根
  `hpcc_samples/` 移入，CMake install 路径同步更新）
- `CLAUDE.md` / `AI_POLICY.md` — 上游 AI 政策文件（保留原位；GitHub 侧交互约束）

## 4. 构建指南

### 4.1 前置（SDK / Python / 工具链）

- HTHPCC SDK 3.10.2.6（`/opt/hpcc`，60/60 deb；htcc 在 `htgpu_llvm/bin`，不在 `bin/`）。
- Python 3.12（conda 3.12.11 + venv；构建 venv 与测试 venv 分离）。
- gcc/g++ 11.4 + make 4.3（Ubuntu 22.04 基线；离线机经 build-essential 依赖闭包安装）。
- 47 个 cp312 构建依赖 wheel（离线 wheelhouse；清单 `mars/DEPS.md`）。
- 磁盘 ≥ 40 GB；内存每 job 约 2 GB。

### 4.2 环境变量（完整 export 块）

```bash
export HPCC_PATH=/opt/hpcc
export PATH=$HPCC_PATH/htgpu_llvm/bin:$HPCC_PATH/tools/cu-bridge/tools:$HPCC_PATH/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/lib:$HPCC_PATH/htgpu_llvm/lib:$HPCC_PATH/ompi/lib:$LD_LIBRARY_PATH
# 宿主 g++ TU 需 SDK 头全子目录（htcc 有内置兜底、g++ 没有）；排除 thrust/hctlass（limits.h 遮蔽）
export CPLUS_INCLUDE_PATH=$HPCC_PATH/include:$(ls -d $HPCC_PATH/include/*/ | grep -vE '/(thrust|hctlass)/$' | tr '\n' ':' | sed 's/:$//')
export C_INCLUDE_PATH=$CPLUS_INCLUDE_PATH
export CUCC_CMAKE_ENTRY=2 CUCC_USE_GOPENMP=1 CUCC_TARGETS=htcore1000
export TORCH_CUDA_ARCH_LIST=8.0 BUILD_TEST=0 USE_NINJA=0 MAX_JOBS=<核数>
export USE_DISTRIBUTED=1 USE_SYSTEM_NCCL=1 USE_GLOO=1 USE_MPI=0
export CUBRIDGE_HOME=<每次构建独立目录>   # 避免并行构建竞态
# 版本注入（PEP 440 本地段 +torch<ver>-hpcc<SDK>，经 generate_torch_version.py）：
export PYTORCH_HPCC_VERSION=3.10.2.6 HPCC_VERSION=3.10.2.6
```

### 4.3 编译器包装目录（cu-bridge）

`CUCC_PATH=$HPCC_PATH/tools/cu-bridge`；PATH 加 `cu-bridge/tools`（nvcc 接口经
cucc 包装器转调 htcc）。`cmake_hpcc` / `make_hpcc` 为 CMake 构建入口。

### 4.4 构建步骤（命令 + 产物）

```bash
bash mars/scripts/build.sh main <jobs> direct   # 推荐：含产物门禁（<ver> 为目录标签）
# 或直接：python setup.py bdist_wheel
# 产物：dist/torch-2.17.0a0+torch2.17.0a0.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl
# （version.txt=2.17.0a0；本地段连字符式标识经 PEP 427/440 归一化为点号式）
```

产物硬门槛（防假 PASS）：wheel 存在 + 体积下限（>100MB）+ 名称匹配（归一化点号式
期望名，build.sh 已按新口径更新）+ `torch/_C*.so` 存在 + 日志无 `\] Error [0-9]+` +
`nm -D` 抽检（hc* 符号在位、mc* 为 0、ldd 缺失 0、libtorch_cuda 实链 hccl）。

### 4.5 内存/资源提示（实机踩坑）

- `MAX_JOBS` 按核数/内存调整（~2GB/job；验证机 128 核 / 2TB）。
- 并行构建务必独立 `CUBRIDGE_HOME`（cu-bridge farm 竞态）。
- 共享 GPU 争用时驱动 `htccCreateQueueBlock ioctl timeout` 重试自愈，非缺陷。

## 5. 已知问题与规避（实机编译总结）

1. **cu-bridge cmake_hpcc 吞 make 退出码**（BUILD_RC 假 0、wheel 打包旧库）→ 门禁三件：RC + 日志级 `\] Error [0-9]+` 检测 + 关键 .so mtime/内容抽检（build.sh 已内置）。
2. **htcc 拒绝部分 NVIDIA PTX/asm**（cutlass 4.x red.gpu "l"、ChunkCat asm、TMA static_launcher、Conv_v7 语法）→ USE_HPCC 门控/fallback 逐项处置；main 线另补 htcc asm fallback 与 ubsan 宏/warp shuffle 恢复（86a6083ee04）。
3. **SDK 头文件子目录**：宿主 g++ TU 需 `$HPCC_PATH/include` 全子目录；排除 thrust/hctlass（thrust/limits.h 遮蔽系统 limits.h 级联错误）。
4. **htcc 位置**：`$HPCC_PATH/htgpu_llvm/bin/htcc`（不在 `bin/`，后者为 hpccinfo/hcclras/ht-report 等运行时工具）；`which htcc` 失败 ≠ SDK 缺件。
5. **命名替换误伤**：multicast `mc_` 前缀（mc_addr_）、`mxn` 矩阵术语等自然词 → 保护清单 + 长串优先 + verify 残留扫描 + 专项抽查。
6. **gitlink-only 子模块**（psimd 类小型子模块离线包为占位）→ CMake 配置报子模块不完整；从本地完整对象库重传，`git submodule status` 全量核对。
7. **CMakeCache 残留**：切 cmake 开关（USE_DISTRIBUTED 等）后旧值不自动 reconfigure → sed 缓存 + touch CMakeLists.txt 强制重配置。
8. **htcc 静默失败开关**（`-htgpu-hoist-else-arrive` 类：静默 exit 0 不产 .o，链接期才暴露）→ 可疑开关逐 TU 隔离验证。
9. **hctlass 头包含顺序**：cu-bridge `cuda_bf16.h` 无条件 `#define __HPCC_NO_BFLOAT16_CONVERSIONS__` → hctlass 头必须先于 ATen/cuda_bf16 链包含。
10. **nccl2 新后端结构（main 新增）**：上游 main 分布式重构为 nccl2 新后端；hcclConfig_v21400 缺 NCCL 2.27+ 字段（commName/collnetEnable/CTAPolicy 等）→ config 字段访问与 2.27+ 分支必须 `!USE_HPCC` 门控（ProcessGroupNCCL/Lazy/Shrink/Backend，3eb2952052d 等）；SDMA impl 需扩展至五设备键（CUDA/PrivateUse1/CPU/XPU/MPS，517c9b6312a）否则设备键缺失编译失败。
11. **layer_norm/group_norm param_t 门控（main 新增）**：上游 2.17 layer_norm kernel 新增 param_t 模板参数（gamma/beta 可与 T 不同）；hpcc opt kernel 以 T 取 gamma/beta → param_t≠T 实例化 `if constexpr` 编译期门控走标准 kernel（fcde9956612 / bd4cb2b9b02；功能不受影响，opt 路径仅同型参数生效）。
12. **kineto MetadataFieldCatalog/世代 pin（main 新增）**：随仓 kineto 的元数据字段目录与 CUPTI 12.x 世代较新，SDK hcpti 为 CUPTI ~11.6 世代（缺同步活动 cudaEventId 字段、缺 OCC_LIMIT_BARRIERS、哨兵常量不同）→ USE_HPCC 传入 kineto 编译定义（libkineto CMakeLists propagation）+ CuptiActivity.h 字段级降级；kineto 世代与 SDK hcpti 世代必须对齐核查，否则编译失败或剖析元数据错误。
13. **PEP 427/440 归一化双口径（main 新增）**：mars 版本标识连字符式 `torch2.17.0a0-hpcc3.10.2.6`，wheel 文件名/METADATA 本地段归一化为点号式 `+torch2.17.0a0.hpcc3.10.2.6` → 断言/工具按 SDK 后缀 token 匹配（functional_test mars_suffix 口径）；文档双口径并记。
14. **hpcc 上下文包含缺失（main 新增）**：部分 ATen 原生 TU 需显式 hpcc 上下文包含（bffeba4d927，10 文件 +1 行）——新基线合并后按编译报错逐文件补齐。

## 6. 验证状态（真卡已完成）

验证环境：Mars GPU 双卡 64GB 离线真卡机（口径见 `mars/ENV.md`）。构建与真卡
验证 2026-12-24/25 完成（远程实跑）。

- ✅ 全量构建：产物 `torch-2.17.0a0+torch2.17.0a0.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl`
  （346,532,310 B，sha256 `1021a2f0e037c60382213828a6d6fb6d8e473cc7fe2daf77c7ee60d1c216865d`）
- ✅ 功能测试：`python mars/tests/functional_test.py 2.17.0a0` → **27/27 PASS**
  （冒烟/版本元数据 5 + torch.where 位精确 4 + 算子精度 13 + 训练循环 2 + checkpoint 2 + autocast 1）
- ✅ 分布式：`torchrun --nproc_per_node=2 mars/tests/dist_test.py` → **5/5 PASS**
  （hccl 后端 init、all_reduce、all_gather、broadcast、双卡训练参数同步）
- ✅ CA-1 冒烟：**14/14 PASS**（special.i1/i1e CUDA Half/BFloat16 干净报错 =
  ACL-12239 既有处置，断言在案）
- ✅ CA-1 wheel 自检：verify_wheel.py 参数化后全过（文件名/METADATA/WHEEL 标签/
  torch/version.py 字段）
- **测试覆盖明细**：五类覆盖率清单见 `mars/reports/`（ops-coverage.md / api-coverage.md，
  四态追踪，不支持项注明原因）；测试代码见 `mars/tests/`（可复现，文件头注明运行条件：
  venv + HPCC_PATH + CUDA_VISIBLE_DEVICES；runner 头部注明 2026-12-25 远程实跑 27/27）；
  覆盖率总结同步至 README「功能」节（中英两版一致）。
- **Runner 可复现说明**（mars-hpcc-github §5A 门禁）：本会话（文档落地会话）未对 main 版
  runner 本地复跑——真卡为远程离线机；远程实跑命令即 `mars/tests/` 文件头所载命令，
  结果（27/27、5/5）以远程实跑日志为证，runner 相对路径已对仓库结构自检。

### 审计记录（README 禁入，本节承载——mars-hpcc-github §6 2026-12-24 补充）

| 日期 | 场景 | 结论 | 误报定性 | 处理 |
|---|---|---|---|---|
| 2026-12-25 | main 规范文档落地前全树审计（audit.sh 检查 1–6）首跑 | 真命中：源码注释含厂商禁串 14 处（9 文件：cuda.cmake / caffe2/CMakeLists.txt / int4mm.cu / ScaledGroupMM.cu / GroupMM.cu / AsyncMM.cu / attention.cu / Ops.cpp / CUDASymmetricMemoryOps.cu）+ X 系型号 2 处（int4mm.cu / CUDASymmetricMemoryOps.cu） | — | 按 2.13/2.15 判例口径清理（注释改写为中性技术口径；1 处错误消息字符串同步改写；零运行语义变更），清理后重跑 |
| 2026-12-25 | 清理后重跑全树审计 | **git 内容真命中 0**；余 5 处名面命中，逐条定性误报/树外（见下表），记录放行 | 见下表 | 留档；后续推送前重跑同口径 |

重跑余留命中定性（均非 git 内容真命中；本表按不触发扫描口径转述，禁串原文不落地）：

| 命中 | 定性 | 依据 |
|---|---|---|
| `agent_space/pgnccl_hpp.delta`、`agent_space/csm_theirs.cu`（厂商禁串子串） | 树外 scratch | git-ignored 构建会话中间产物（三方合并 delta 草稿），非 git 内容、永不入库；CLAUDE.md 约定该目录不提交 |
| `scripts/codeowners/CODEOWNERS`（CI 文件名命中） | 名面误报 | 上游工具生成物，文件自述「GitHub 不读取此文件」、非活跃治理配置；按源码原始结构保留（§6A.1）；活跃 CI（.github/、.ci/）已零 CI 清理 |
| `tools/linter/adapters/flake8_linter.py`（lint 规则编号） | 已知误报 | flake8 规则编号（lint 超时正则），非 GPU 型号；判例库在案 |
| `torch/testing/_internal/torchci/populate_clickhouse_owners.py`（password 传参） | 名面误报 | 关键字传参为变量透传、无凭据值；上游代码 |

> third_party 子模块物化内容本轮未命中（gitlink 未物化禁串）；如后续构建物化
> 再命中，按 mars-hpcc-audit 判例库定性。

## 7. 已知限制 / 边界

- **fp8×fp8 GEMM**（RowwiseScaledMM/ScaledGroupMM）：硬件不支持（上游 sm90 专用），
  `!USE_HPCC` 门控干净报错——硬件限制。
- **GroupMM bf16 fast path**：SDK 能力缺口，fallback 数值正确、性能降级——已提 SDK 需求。
- **AsyncMM / TMA / CUtensorMap**：sm90 架构不匹配 + hccl 缺 chunk-signal/wait 原语
  ——架构限制（决策：接受缺口，stub 保 schema）。
- **torchcomms / nccl2 新后端、symm_mem 子集**：hcclConfig_v21400 缺 2.27+ 字段、
  hccl 缺设备侧信号原语与弹性 API、symm_mem 驱动 API 句柄流 hcpti 不提供——编译
  门控/干净降级；**传统 ProcessGroupNCCL 后端可用**（分布式 5/5）。
- **SDMA 快速路径（hcclAllReduceExt 类）未移植到 nccl2 新后端结构**（main 新增）：
  性能面缺口，标准集合路径功能正确——后续迭代（mars/docs/KNOWN-ISSUES.md A.10）。
- **layer_norm/group_norm hpcc opt 路径**：param_t≠T 实例化编译期门控走标准 kernel
  ——功能不受影响（opt 路径仅同型参数生效）。
- **jiterator 关闭**：special 函数走传统 gpu_kernel 路径。
- **special.i1/i1e CUDA Half/BFloat16**：干净报错 `not implemented`（上游潜在缺陷
  ACL-12239），schema 保持。
- **torch.compile / AOTInductor**：支持面不完整（triton 生态包未随核心 wheel 分发；
  可选 triton-mars / flash-attention-mars 生态）；eager 主路径不受影响。
- 逐条清单与四态（支持/不支持/初判不支持/转支持）：`mars/reports/` +
  `mars/docs/KNOWN-ISSUES.md`；转支持记录（int4mm，2.13 线历史）：
  `mars/docs/PORT-HISTORY.md`。

## 8. 相关技能

- `mars-hpcc-torch`（本项目移植方法论）/ `mars-hpcc-github`（仓库与发布规范、mars/
  目录规范）/ `mars-hpcc-offline-build`（离线真卡构建）/ `mars-hpcc-convert`（命名
  迁移 CLI）/ `mars-hpcc-audit`（推送前审计门禁）
- （技能为本地资产，不随仓库推送，仅列名）