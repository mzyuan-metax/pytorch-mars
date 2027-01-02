# AGENTS.md — pytorch-mars

> 面向 AI agent 与开发者：本仓库是什么、如何编译与测试、迁移概要，以及实机关键坑。
> 本文件不含厂商源码细节与运维凭据。本文件是仓内 **mars 版本标识 / SDK 版本号**
> 的唯一载体（README 禁 SDK 版本号，mars-hpcc-github §5.2）。

## 1. 仓库概述

- **项目**：PyTorch（上游官方 tag `v2.16.0`，基线 commit `27e20e8715c941909a0fabc8d9efb408936a04b1`；版本文件 `version.txt` = 2.16.0）。
- **Mars 版本**：`torch2.16-hpcc3.10.2.6`（新标识口径）；wheel 本地版本段 `+torch2.16.0-hpcc3.10.2.6`（文件名/METADATA 归一化形态 `+torch2.16.0.hpcc3.10.2.6`，PEP 440 本地段；安装后 `torch.__version__` 保留原始连字符形态）。构建经 `tools/generate_torch_version.py` 注入（`PYTORCH_HPCC_VERSION`）；2.15 线存量产物（`2.15.0+mars3.10.2.6` 等旧标识）存量保留不回填。
- **目标栈**：Mars HTHPCC（hpcc SDK 3.10.2.6），GPU 架构 `htcore1000`（`CUCC_TARGETS` 口径）；cu-bridge 呈现 CUDA 11.6 接口（`torch.version.cuda` = 11.6，CUDA 兼容语义保留）；通信库 hccl。
- **迁移概要**：系统化命名适配（源栈命名空间 → hc/ht/hpcc/Mars 目标命名空间，边界感知替换；`torch.cuda` 设备命名空间保留不改）+ 构建链对齐（恢复 setup.py + tools/setup_helpers 链对接 cu-bridge cmake_hpcc）+ USE_HPCC 设备门控；非重写。版本升级链：2.13 适配层三方合并注入官方 v2.15.0（68 冲突人工解决）→ **2.15→2.16 三方合并**（base=官方 v2.15.0 / ours=官方 v2.16.0 / theirs=2.15 适配树；415 冲突全人工分类解决：治理文件保持删除 / kineto 迁址适配重落（third_party/kineto → torch/csrc/profiler/kineto）/ nccl2 门控迁移（commName 与 2.27/2.28 config 字段）/ GroupMM 快路径门控迁移至 kernel selector / MX·DPC++ 更名误伤修复）；2.16 上游结构变化：传统 ProcessGroupNCCL 后端移除（nccl2 为唯一 NCCL 后端）、kineto 子树迁址、dynolog_headers 顶层内联。
- **分支**：`2.16`（本分支：2.16.0 线版本分支，承载 2.16 适配/优化；代码移植完成、待真机验证，main 晋升不在本线范围——待真机验证通过后另批）+ `main`（2.15.0 线＝最新移植版本线，中英双版 README + 全版本支持矩阵；原上游 main 基线 2.17.0a0 线归档于 `main-2.17-archive`，回退锚点）+ 其他上游 tag 版本分支（`2.15` 等各自承载对应版本的适配/优化，增量提交）。

## 2. 迁移规则与工具（固化在技能，本文件不赘列）

- **转换 CLI**：`mars-hpcc-convert` 技能（scan / apply / verify；边界感知命名转换）。
- **保护项规则**：`macademia`（官方测试变量）、`MX_SCALE`/`mxfp4` 类浮点术语、`mxn` 矩阵术语、tokenizer 词表自然词不替换（完整表见技能 references）。
- **本项目方法论**：`mars-hpcc-torch` 技能（S1–S6 全流程 + 已知坑 top-12）。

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
# 版本注入（PEP 440 本地段 +torch<全版本>-hpcc<SDK>，新标识口径）：
export PYTORCH_HPCC_VERSION=3.10.2.6 HPCC_VERSION=3.10.2.6
```

### 4.3 编译器包装目录（cu-bridge）

`CUCC_PATH=$HPCC_PATH/tools/cu-bridge`；PATH 加 `cu-bridge/tools`（nvcc 接口经
cucc 包装器转调 htcc）。`cmake_hpcc` / `make_hpcc` 为 CMake 构建入口。

### 4.4 构建步骤（命令 + 产物）

```bash
bash mars/scripts/build.sh 2.16 <jobs> direct   # 推荐：含产物门禁
# 或直接：python setup.py bdist_wheel
# 产物：dist/torch-2.16.0+torch2.16.0.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl
#（文件名归一化形态；体积待真机构建后回填，2.15 线参考约 281 MB）
```

产物硬门槛（防假 PASS）：wheel 存在 + 体积下限（>100MB）+ 名称匹配 + `torch/_C*.so`
存在 + 日志无 `\] Error [0-9]+` + `nm -D` 抽检（hc* 符号 352 在位、mc* 为 0、ldd
缺失 0、libtorch_cuda 实链 hccl）。

### 4.5 内存/资源提示（实机踩坑）

- `MAX_JOBS` 按核数/内存调整（~2GB/job；验证机 128 核 / 2TB）。
- 并行构建务必独立 `CUBRIDGE_HOME`（cu-bridge farm 竞态）。
- 共享 GPU 争用时驱动 `htccCreateQueueBlock ioctl timeout` 重试自愈，非缺陷。

## 5. 已知问题与规避（实机编译总结）

1. **cu-bridge cmake_hpcc 吞 make 退出码**（BUILD_RC 假 0、wheel 打包旧库）→ 门禁三件：RC + 日志级 `\] Error [0-9]+` 检测 + 关键 .so mtime/内容抽检（build.sh 已内置；r22 实证）。
2. **2.15 `_C.so` install 仅 `if(SKBUILD)` 生效** → setuptools 路径 wheel 缺 `torch/_C*.so`、import torch 必败 → 已补非 SKBUILD `else()` install 规则（torch/CMakeLists.txt；r19→r20 实证）。
3. **htcc 拒绝部分 NVIDIA PTX/asm**（cutlass 4.x red.gpu "l"、ChunkCat asm、TMA static_launcher、Conv_v7 语法）→ USE_HPCC 门控/fallback 逐项处置（GroupMM/ScaledGroupMM/AsyncMM 见 KNOWN-ISSUES）。
4. **SDK 头文件子目录**：宿主 g++ TU 需 `$HPCC_PATH/include` 全子目录；排除 thrust/hctlass（thrust/limits.h 遮蔽系统 limits.h 级联错误）。
5. **htcc 位置**：`$HPCC_PATH/htgpu_llvm/bin/htcc`（不在 `bin/`，后者为 hpccinfo/hcclras/ht-report 等运行时工具）；`which htcc` 失败 ≠ SDK 缺件。
6. **NCCL 版本头与 config 结构不一致**：HCCL_VERSION_CODE=23004（`torch.cuda.nccl.version()` 报 (2,30,4)）但 hcclConfig 仍 v21400 → config 字段访问必须 USE_HPCC 门控（NcclApi 2.27/2.28 分支）。
7. **命名替换误伤**：multicast `mc_` 前缀（mc_addr_）、`mxn` 矩阵术语等自然词 → 保护清单 + 长串优先 + verify 残留扫描 + 专项抽查（transpose_mxn→transpose_htn 误伤已回退）。
8. **launcher 分派语义**：gpu_kernel_opaque（位级选择）与 dynamic-cast 分派差异产生 fp32→uint32 值转换损坏（where P0）→ 分派语义核对入评审清单 + 算子矩阵兜底。
9. **gitlink-only 子模块**（psimd 类小型子模块离线包为占位）→ CMake 配置报子模块不完整；从本地完整对象库重传，`git submodule status` 全量核对。
10. **CMakeCache 残留**：切 cmake 开关（USE_DISTRIBUTED 等）后旧值不自动 reconfigure → sed 缓存 + touch CMakeLists.txt 强制重配置。
11. **htcc 静默失败开关**（`-htgpu-hoist-else-arrive` 类：静默 exit 0 不产 .o，链接期才暴露）→ 可疑开关逐 TU 隔离验证（2.8 Shape.cu 源码级关闭）。
12. **hctlass 头包含顺序**：cu-bridge `cuda_bf16.h` 无条件 `#define __HPCC_NO_BFLOAT16_CONVERSIONS__` → hctlass 头必须先于 ATen/cuda_bf16 链包含（int4mm 实做实证）。

## 6. 验证状态

**2.16 线（本分支）：待真机验证**——代码移植 + 静态检查完成；构建/功能 27 项/
分布式 5 项/CA-1 14 项待真机环境可用后执行（清单见 mars/docs/UPSTREAM-TRACK.md
2.16 行与交付报告）。

以下为 2.15 线真机数据（参照基线；2.16 线真机验证后刷新）。

验证环境：Mars GPU 双卡 64GB 离线真卡机（口径见 `mars/ENV.md`），r27 wheel（2026-12-19）。

- ✅ 全量构建：BUILD_RC=0，wheel 281 MB（sha256 `d907caa11e56f80813e9cd694255ad2846afd8f3400660f1ca9cceb5cbf9cc29`）；import torch → `2.15.0+mars3.10.2.6` / cuda True / 2 卡
- ✅ 功能测试 27/27：版本/CUDA 元数据 5、torch.where P0 位精确 4、算子精度 13（fp32/fp16，GPU vs CPU）、训练循环 2、checkpoint 位精确 2、autocast 1
- ✅ 分布式 5/5（hccl 双卡，torchrun）：init、all_reduce sum/mean 位精确、all_gather、broadcast、双卡训练参数同步
- ✅ CA-1 冒烟 14/14：special.i0/i0e 全 dtype、i1/i1e float/double + CUDA Half/BFloat16 干净报错断言、GPU↔CPU 一致性
- ✅ 防假 PASS：`nm -D` hc*（hccl/hcdnn/hcblas/hcpti 等）符号 352、mc* 符号 0、ldd 缺失依赖 0、libtorch_cuda 实链 hccl
- ✅ int4mm（W4A16）：2.13 G2 真卡 24/24（CPU 参考 ground truth）；2.15 代码继承（未单独真机复测，如实标注）
- **测试覆盖明细**：五类覆盖率清单见 `mars/reports/`（ops-coverage.md / api-coverage.md，不支持项注明原因，四态追踪）；测试代码见 `mars/tests/`（可复现，一键运行）；覆盖率总结同步至 README「功能」节。

## 7. 已知限制 / 边界

- **fp8×fp8 GEMM**（RowwiseScaledMM/ScaledGroupMM）：硬件不支持（上游 sm90 专用），`!USE_HPCC` 门控干净报错——硬件限制。
- **GroupMM bf16 fast path**：SDK 能力缺口（hctlassContiguousGroupedGemm 不支持 bf16×bf16；cutlass 4.x PTX 被 htcc 拒绝），fallback 数值正确、性能降级——已提 SDK 需求。
- **AsyncMM / TMA / CUtensorMap**：sm90 架构不匹配 + hccl 缺 chunk-signal/wait 原语——架构限制（决策：接受缺口，stub 保 schema）。
- **nccl2 后端（2.16 唯一 NCCL 后端）、symm_mem NCCL/CUDA 后端**：2.16 上游移除传统 ProcessGroupNCCL 后端；nccl2 后端携 USE_HPCC 门控（hcclConfig_v21400 缺 commName 等 2.27+ 字段、commConfig/split/shrink 路径门控），真机可用性待验证；symm_mem 驱动 API 句柄流与 hcpti 不兼容——干净降级，待 hccl 补齐。
- **jiterator 关闭**：special 函数走传统 gpu_kernel 路径。
- **special.i1/i1e CUDA Half/BFloat16**：干净报错 `not implemented`（上游潜在缺陷 ACL-12239），schema 保持。
- **torch.compile / AOTInductor**：支持面不完整（triton 生态包未随核心 wheel 分发；可选 triton-mars / flash-attention-mars 生态）；eager 主路径不受影响。
- **int4mm 约束**：`qGroupSize ≤ 128`（实证）；K%128==0 与尾部 N tile 完整（host padding 契约），越界干净报错。
- 逐条清单与四态（支持/不支持/初判不支持/转支持）：`mars/reports/` + `mars/docs/KNOWN-ISSUES.md`；转支持记录（int4mm）：`mars/docs/PORT-HISTORY.md`。

## 8. 相关技能

- `mars-hpcc-torch`（本项目移植方法论）/ `mars-hpcc-github`（仓库与发布规范、mars/ 目录规范）/ `mars-hpcc-offline-build`（离线真卡构建）/ `mars-hpcc-convert`（命名迁移 CLI）/ `mars-hpcc-audit`（推送前审计门禁）
- （技能为本地资产，不随仓库推送，仅列名）
