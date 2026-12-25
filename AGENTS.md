# AGENTS.md — pytorch-mars

> 面向 AI agent 与开发者：本仓库是什么、如何编译与测试、迁移概要，以及实机关键坑。
> 本文件不含厂商源码细节与运维凭据。本文件是仓内 **mars 版本标识 / SDK 版本号**
> 的唯一载体（README 禁 SDK 版本号，mars-hpcc-github §5.2）。

## 1. 仓库概述

- **项目**：PyTorch（上游官方 tag `v2.14.0`，基线 commit `da3d98745c4` "baseline: official upstream source tree"；版本文件 `version.txt` = 2.14.0a0——官方 v2.14.0 tag 的 version.txt 本就是 2.14.0a0，上游约定，非矛盾）。
- **Mars 版本**：`torch2.14.0a0-hpcc3.10.2.6`（新标识连字符式口径）；wheel 文件名 / METADATA 版本段经 PEP 427/440 归一化为点号式 `+torch2.14.0a0.hpcc3.10.2.6`（双口径并记；PEP 440 本地段）。
- **目标栈**：Mars HTHPCC（hpcc SDK 3.10.2.6），GPU 架构 `htcore1000`（`CUCC_TARGETS` 口径）；cu-bridge 呈现 CUDA 11.6 接口（`torch.version.cuda` = 11.6，CUDA 兼容语义保留）；通信库 hccl。
- **迁移概要**：2.13 适配层三方合并（theirs=2.13 适配树，44 冲突全人工解决）+ 构建链恢复对齐（setup.py + tools/setup_helpers 链对接 cu-bridge cmake_hpcc）+ USE_HPCC 设备门控 + 2.14 线构建修复（kineto 世代对齐、nccl2 hccl 版本缺口门控、GRAPH_TRACE/array_of/CUtensorMap/DynamicCast 合并伪影等，见 §5）；非重写。
- **分支**：`main`（跟上游 main 迭代，上游 main 基线 2.17.0a0，全英文 README + 全版本支持矩阵）+ 上游 tag 版本分支（本分支 `2.14` 及其他版本分支各自承载该版本的适配/优化，增量提交）。
- **tag**：`2.14.0-mars3.10.2.6`（GitHub/Gitee 双仓；Release 附件 wheel
  `torch-2.14.0a0+torch2.14.0a0.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl`，
  329,830,077 B，sha256 `d753f015…c6f`——Gitee 附件超限，正文挂 GitHub 下载链接）。

## 2. 迁移规则与工具（固化在技能，本文件不赘列）

- **转换 CLI**：`mars-hpcc-convert` 技能（scan / apply / verify；边界感知命名转换）。
- **保护项规则**：`macademia`（官方测试变量）、`MX_SCALE`/`mxfp4` 类浮点术语、`mxn` 矩阵术语、tokenizer 词表自然词不替换（完整表见技能 references）。
- **本项目方法论**：`mars-hpcc-torch` 技能（S1–S6 全流程 + 已知坑）。

## 3. 目录结构

- `aten/ c10/ torch/ caffe2/ tools/ test/` — 上游源码与测试（命名适配 + USE_HPCC 门控；上游原始结构不重组）
- `hpcc_tools/` — 构建入口包装（build_and_run.sh / env.sh；历史落位，先于 mars/ 规范）
- `mars/` — 移植新增全部文件：README / QUICK_START（详细编译验证运行）/ ENV（真机环境快照）/ PERF + benchmarks（性能台账）/ PROMPT（完整提示词）/ DEPS（依赖单一事实源）/ docs（PORT-HISTORY、KNOWN-ISSUES、PORT-DIFF、UPSTREAM-TRACK）/ reports（四态覆盖清单）/ tests（可复现测试代码）/ scripts（构建与依赖安装）/ samples（Demo 案例）
- `README_PYTORCH.md` — 上游 README 保留（另有 `mars/README.orig.md` 备份）
- `mars/samples/` — Demo 案例（libtorch_demo、cpp_extension_cuda_demo；CMake install 同步路径）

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
# 版本注入（mars 版本标识 torch2.14.0a0-hpcc3.10.2.6 → PEP 440 本地段；
# wheel 文件名/METADATA 经 PEP 427/440 归一化为点号式 +torch2.14.0a0.hpcc3.10.2.6）：
export PYTORCH_HPCC_VERSION=3.10.2.6 HPCC_VERSION=3.10.2.6
```

### 4.3 编译器包装目录（cu-bridge）

`CUCC_PATH=$HPCC_PATH/tools/cu-bridge`；PATH 加 `cu-bridge/tools`（nvcc 接口经
cucc 包装器转调 htcc）。`cmake_hpcc` / `make_hpcc` 为 CMake 构建入口。

### 4.4 构建步骤（命令 + 产物）

```bash
bash mars/scripts/build.sh 2.14 <jobs> direct   # 推荐：含产物门禁
# 或直接：python setup.py bdist_wheel
# 产物：dist/torch-2.14.0a0+torch2.14.0a0.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl
# （version.txt=2.14.0a0；本地段为 mars 标识连字符式口径经 PEP 427/440 归一化的
#  点号式，双口径并记见 §1；build.sh 产物名门禁按归一化点号式校验）
```

产物硬门槛（防假 PASS）：wheel 存在 + 体积下限（>100MB）+ 名称匹配 + `torch/_C*.so`
存在 + 日志无 `\] Error [0-9]+` + `nm -D` 抽检（hc* 符号在位、mc* 为 0、ldd
缺失 0、libtorch_cuda 实链 hccl）。

### 4.5 内存/资源提示（实机踩坑）

- `MAX_JOBS` 按核数/内存调整（~2GB/job；验证机 128 核 / 2TB）。
- 并行构建务必独立 `CUBRIDGE_HOME`（cu-bridge farm 竞态）。
- 共享 GPU 争用时驱动 `htccCreateQueueBlock ioctl timeout` 重试自愈，非缺陷。

## 5. 已知问题与规避（实机编译总结）

1. **cu-bridge cmake_hpcc 吞 make 退出码**（BUILD_RC 假 0、wheel 打包旧库）→ 门禁三件：RC + 日志级 `\] Error [0-9]+` 检测 + 关键 .so mtime/内容抽检（build.sh 已内置）。
2. **htcc 拒绝部分 NVIDIA PTX/asm**（cutlass 4.x red.gpu "l"、ChunkCat asm、TMA static_launcher、Conv_v7 语法）→ USE_HPCC 门控/fallback 逐项处置（GroupMM/ScaledGroupMM/AsyncMM 见 KNOWN-ISSUES）。
3. **SDK 头文件子目录**：宿主 g++ TU 需 `$HPCC_PATH/include` 全子目录；排除 thrust/hctlass（thrust/limits.h 遮蔽系统 limits.h 级联错误）。
4. **htcc 位置**：`$HPCC_PATH/htgpu_llvm/bin/htcc`（不在 `bin/`，后者为 hpccinfo/hcclras/ht-report 等运行时工具）；`which htcc` 失败 ≠ SDK 缺件。
5. **命名替换误伤**：multicast `mc_` 前缀（mc_addr_）、`mxn` 矩阵术语等自然词 → 保护清单 + 长串优先 + verify 残留扫描 + 专项抽查。
6. **launcher 分派语义（where P0 教训）**：gpu_kernel_opaque（位级选择）与 dynamic-cast 分派差异产生 fp32→uint32 值转换损坏 → 分派语义核对入评审清单 + 算子矩阵兜底（2.13 已修复，位精确回归；本分支 functional_test torch.where 4 项回归在案）。
7. **gitlink-only 子模块**（psimd 类小型子模块离线包为占位）→ CMake 配置报子模块不完整；从本地完整对象库重传，`git submodule status` 全量核对。
8. **CMakeCache 残留**：切 cmake 开关（USE_DISTRIBUTED 等）后旧值不自动 reconfigure → sed 缓存 + touch CMakeLists.txt 强制重配置。
9. **htcc 静默失败开关**（`-htgpu-hoist-else-arrive` 类：静默 exit 0 不产 .o，链接期才暴露）→ 可疑开关逐 TU 隔离验证。
10. **hctlass 头包含顺序**：cu-bridge `cuda_bf16.h` 无条件 `#define __HPCC_NO_BFLOAT16_CONVERSIONS__` → hctlass 头必须先于 ATen/cuda_bf16 链包含（int4mm 实做实证）。

**2.14 线特有（本分支新增，区别于 2.13）**：

11. **kineto 世代 / pin 对齐**：2.14 上游把 kineto 改回 gitlink 子模块（pin `15f4784a`，pytorch/kineto）；随仓 kineto 的元数据字段目录（MetadataFieldCatalog.h 静态头）与 CUPTI 12.x 世代较新，SDK hcpti 为 CUPTI ~11.6 世代 → USE_HPCC 传入 kineto 编译定义（libkineto CMakeLists KINETO_DEFINITIONS 传播）+ CuptiActivity.h / CuptiActivityProfiler.cpp 字段级降级（HPCC_SYNC_CUDA_EVENT_ID 宏占位 cudaEventId、HCPTI_SYNCHRONIZATION_INVALID_VALUE 哨兵、OCC_LIMIT_BARRIERS/blockLimitBarriers 门控）；嵌套依赖 fmt/googletest/json/dynolog 需按 pin 物化（tarball 不含 gitlink 内容）。
12. **nccl2 新后端 hccl 版本缺口**：2.14 上游分布式重构出 nccl2 新后端（`c10d/nccl2/`），其代码引用 NCCL 2.27+/2.28+/2.29+ API 与 config 字段（ncclCommRevoke/GetUniqueId/Grow/Suspend/Resume/MemStats/WindowRegister/PutSignal/Signal/AlltoAll、commName、nChannelsPerNetPeer、nvlinkCentricSched、NCCL_CONFIG_UNDEF_INT、ncclMaxRedOp），hccl 版本码虚高但缺这些 API/字段（hcclConfig_v21400 仅 11 字段）→ 全部 `!defined(USE_HPCC)` 门控或映射到 hccl 对应物（HCCL_CONFIG_UNDEF_INT / hcclMaxRedOp）；传统 ProcessGroupNCCL 后端可用（分布式 5/5）。
13. **GRAPH_TRACE 活动类型**：pin 版 kineto 的 ActivityType 无 GRAPH_TRACE（2.13 适配曾引用）→ kineto_shim.cpp 移除该引用。
14. **c10::array_of 缺失**：2.14 的 c10 无 array_of（2.15+ 工具）→ sdp_utils.cpp 的 hpcc flash attention dtype 表改用 std::array。
15. **CUtensorMap / TMA 描述符**：static_launcher/cuda.cpp 的 TMA 描述符路径（case 'M'）引用 CUtensorMap（CUDA 12+/sm90 TMA 驱动类型，CUDA 11.6 兼容运行时无）→ `!defined(USE_HPCC)` 门控 + case 'M' 调用点干净报错（移植 main 同款门控）；属已知架构限制（TMA/sm90 不匹配）。
16. **DynamicCast / DispatchKeyExtractor 合并伪影**：上游 2.14 把 fetch_and_cast case 宏改非限定 → hpcc 路径需专用限定宏 FETCH_AND_CAST_CASE_HPCC / CAST_AND_STORE_CASE_HPCC（含 without-assert 变体）；三方合并 hunk 边界曾丢 DispatchKeyExtractor 一个闭合括号（已修复）。

## 6. 验证状态（真卡已完成）

验证环境：Mars GPU 双卡 64GB 离线真卡机（口径见 `mars/ENV.md`），2026-12-25
远程实跑。本分支验证口径 = 功能 / 分布式 / CA-1 冒烟 / wheel 自检（2.14 未
重跑 2.13 的 G2 445 / G3 152 深度套件，不照搬其数字）。

- ✅ 全量构建：产物 `torch-2.14.0a0+torch2.14.0a0.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl`（329,830,077 B，sha256 `d753f015028864277c3ced6d8beaa217ad6d025286eafa7afaf6ae3f96855c6f`）
- ✅ CA-1 wheel 自检：verify_wheel.py（参数化后）全过——文件名 / METADATA / WHEEL 标签 / torch/version.py 字段 / functorch 在位
- ✅ 功能测试 27/27：`python mars/tests/functional_test.py 2.14.0a0`（冒烟/版本元数据 5 + torch.where 位精确 4 + 算子精度 13 + 训练循环 2 + checkpoint 2 + autocast 1）
- ✅ 分布式 5/5：`torchrun --nproc_per_node=2 mars/tests/dist_test.py`（hccl 后端 init、all_reduce、all_gather、broadcast、双卡训练参数同步）
- ✅ CA-1 冒烟 14/14：ca1-smoke.py（special.i1/i1e CUDA Half/BFloat16 干净报错 = ACL-12239 既有处置，断言在案）
- **测试覆盖明细**：四态覆盖率清单见 `mars/reports/`（ops-coverage.md / api-coverage.md，不支持项注明原因，四态追踪）；测试代码见 `mars/tests/`（可复现，文件头注明运行条件：venv + HPCC_PATH + CUDA_VISIBLE_DEVICES，与 2026-12-25 远程实跑 27/27 / 5/5）；覆盖率总结同步至 README「功能」节。
- **Runner 可复现说明**（mars-hpcc-github §5A 门禁）：真卡为远程离线机，本文档落地会话未本地复跑——远程实跑命令即 `mars/tests/` 文件头所载命令，结果（27/27、5/5）以远程实跑日志为证；runner 相对路径已对仓库结构自检。CA-1 冒烟与 wheel 自检为会话级脚本（ca1-smoke.py / verify_wheel.py），未随仓分发，结论以远程实跑为证。

### 审计记录（README 禁入，本节承载——mars-hpcc-github §6 2026-12-24 补充）

| 日期 | 场景 | 结论 | 误报定性 | 处理 |
|---|---|---|---|---|
| 2026-12-25 | 2.14 规范文档落地提交前全树审计（audit.sh 检查 1–6）首跑 | **git 内容真命中 0**；名面命中 1 处（lint 规则编号，已知误报，见下表）；检查 2（CI/治理）无命中——`.github/`、`.ci/`、根 `CODEOWNERS` 已零 CI 清理移除 | 见下表 | 记录放行；提交后重跑同口径确认 |
| 2026-12-25 | 文档与 mars/ 适配全部落地后重跑全树审计 | **git 内容真命中 0**；余 1 处名面命中（与首跑同一处，定性误报），记录放行 | 见下表 | 留档；推送前重跑同口径 |

重跑余留命中定性（非 git 内容真命中；本表按不触发扫描口径转述，禁串原文不落地）：

| 命中 | 定性 | 依据 |
|---|---|---|
| `tools/linter/adapters/flake8_linter.py`（X 系型号模式命中，lint 规则编号） | 已知误报 | flake8 lint 规则编号（lint 超时正则的行首匹配串），非 GPU 型号；判例在案（与 main-report 分支同口径定性）；上游工具代码，按源码原始结构保留（§6A.1），不改写 |

> 其他口径：`scripts/codeowners/` 下仅上游工具脚本、无 CODEOWNERS 文件（检查 2
> 无命中）；third_party 子模块 gitlink 未物化，本轮无物化内容命中（如后续构建
> 物化再命中，按 mars-hpcc-audit 判例库定性）。源码注释厂商标识残留：本轮全树
> 扫描 0 真命中（2.13 适配层继承的清理结果在位），无需追加清理。

## 7. 已知限制 / 边界

- **fp8×fp8 GEMM**（RowwiseScaledMM/ScaledGroupMM）：硬件不支持（上游 sm90 专用），`!USE_HPCC` 门控干净报错——硬件限制。
- **GroupMM bf16 fast path**：SDK 能力缺口（hctlassContiguousGroupedGemm 不支持 bf16×bf16；cutlass 4.x PTX 被 htcc 拒绝），fallback 数值正确、性能降级——已提 SDK 需求。
- **AsyncMM / TMA / CUtensorMap**：sm90 架构不匹配 + hccl 缺 chunk-signal/wait 原语——架构限制（决策：接受缺口，stub 保 schema）。本分支新增：static_launcher/cuda.cpp TMA 描述符路径（case 'M'）`!defined(USE_HPCC)` 门控 + 调用点干净报错（移植 main 同款门控，§5.15）。
- **nccl2 新后端 hccl 版本缺口（2.14 新增）**：`c10d/nccl2/` 新后端引用 NCCL 2.27+/2.28+/2.29+ API 与 config 字段（commName/nChannelsPerNetPeer/nvlinkCentricSched/NCCL_CONFIG_UNDEF_INT/ncclMaxRedOp/弹性与信号 API 等），hccl（hcclConfig_v21400 仅 11 字段）缺失——`!defined(USE_HPCC)` 门控或映射 hccl 对应物；传统 ProcessGroupNCCL 后端可用（分布式 5/5）。待 hccl 补齐。
- **kineto 世代对齐（2.14 新增）**：pin 版 kineto 元数据字段目录为 CUPTI 12.x 世代，hcpti 为 CUPTI ~11.6 世代——字段级降级（同步事件 id 占位、哨兵值、barrier 门控），profiler 功能以 hcpti 支持面为限（§5.11）。
- **jiterator 关闭**：special 函数走传统 gpu_kernel 路径。
- **special.i1/i1e CUDA Half/BFloat16**：干净报错 `not implemented`（上游潜在缺陷 ACL-12239），schema 保持。
- **torch.compile / AOTInductor**：支持面不完整（triton 生态包未随核心 wheel 分发；可选 triton-mars / flash-attention-mars 生态）；eager 主路径不受影响。
- **int4mm 约束**（2.13 适配层继承）：`qGroupSize ≤ 128`（实证）；K%128==0 与尾部 N tile 完整（host padding 契约），越界干净报错。
- 逐条清单与四态（支持/不支持/初判不支持/转支持）：`mars/reports/` + `mars/docs/KNOWN-ISSUES.md`；转支持记录（int4mm）：`mars/docs/PORT-HISTORY.md`。

## 8. 相关技能

- `mars-hpcc-torch`（本项目移植方法论）/ `mars-hpcc-github`（仓库与发布规范、mars/ 目录规范）/ `mars-hpcc-offline-build`（离线真卡构建）/ `mars-hpcc-convert`（命名迁移 CLI）/ `mars-hpcc-audit`（推送前审计门禁）
- （技能为本地资产，不随仓库推送，仅列名）
