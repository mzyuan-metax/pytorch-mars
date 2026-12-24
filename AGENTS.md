# AGENTS.md — pytorch-mars（2.0 分支）

> 面向 AI agent 与开发者：本仓库是什么、如何编译与测试、迁移概要，以及实机关键坑。
> 本文件不含厂商源码细节与运维凭据。本文件是仓内 **mars 版本标识 / SDK 版本号**
> 的唯一载体（README 禁 SDK 版本号，mars-hpcc-github §5.2）。

## 1. 仓库概述

- **项目**：PyTorch（基线：**早期适配基线树导入**——非纯官方 tag 基线，如实
  标注；版本文件 `version.txt` = 2.0.0）。
- **Mars 版本**：`torch2.0-hpcc3.10.2.6`（新标识口径）；存量发布产物版本段
  `2.0.0+mars3.10.2.6`（旧标识，存量保留不回填；PEP 440 本地段）。
- **目标栈**：Mars HTHPCC（hpcc SDK 3.10.2.6），GPU 架构 `htcore1000`
  （`CUCC_TARGETS` 口径）；cu-bridge 呈现 CUDA 11.6 接口（`torch.version.cuda`
  = 11.6，CUDA 兼容语义保留）；通信库 hccl。
- **Python**：**cp310**（上游版本边界：torch 2.0 functorch/dynamo C++ 绑定为
  CPython ≤3.11 内部 ABI，py3.12 不可编译；构建 venv 与测试 venv 分离）。
- **迁移概要**：命名空间迁移（源栈命名空间 → hc/ht/hpcc/Mars 目标命名空间，
  边界感知替换；`torch.cuda` 设备命名空间保留不改）+ 工具链适配：
  - `cmake/public/cuda.cmake` 头部版本检测 USE_HPCC 门控（2.0 时代
    `__wcuda_version_internal__` 链接缺口）；
  - 移除 htcc 不识别的 `-mllvm -htgpu-*` 开关；
  - `__builtin_htc_*` / `thrust::hc` / kineto hcpti 接口适配；
  - cpp_extension SDK 头目录（hcr/hckl/htsml/hctx）；
  - mha_blas 头宏（HCBLASAPIENTRY）+ MHA-BLAS 后端缺口干净降级（见 §7）；
  - torch_cpu 驱动链接：2.0 cmake 无 `CUDA::cuda_driver` target，回退直接
    路径链接 cu-bridge libcuda（wcuda* 解析）；
  - Dependencies.cmake 版本变量非空守卫。
- **分支**：`main`（上游 main 基线，全英文 README + 全版本支持矩阵）+ 上游 tag
  版本分支（本分支 `2.0` 及其他版本分支各自承载该版本的适配/优化，增量提交）。

## 2. 迁移规则与工具（固化在技能，本文件不赘列）

- **转换 CLI**：`mars-hpcc-convert` 技能（scan / apply / verify；边界感知命名转换）。
- **保护项规则**：`macademia`（官方测试变量）、`MX_SCALE`/`mxfp4` 类浮点术语、
  `mxn` 矩阵术语、tokenizer 词表自然词不替换（完整表见技能 references）。
- **本项目方法论**：`mars-hpcc-torch` 技能（S1–S6 全流程 + 已知坑 top-12）。

## 3. 目录结构

- `aten/ c10/ torch/ tools/ test/` — 上游源码与测试（命名适配 + USE_HPCC
  门控；上游原始结构不重组）
- `hpcc_tools/` — 构建入口包装（build_and_run.sh / env.sh / BUCK.oss；历史落位，
  先于 mars/ 规范）
- `hpcc_tests/` — 移植期算子/模型测试套件（路径引用已同步指向 mars/samples/）
- `mars/` — 移植新增全部文件：README / QUICK_START（详细编译验证运行）/ ENV（真机
  环境快照）/ PERF + benchmarks（性能台账）/ PROMPT（完整提示词）/ DEPS（依赖单一
  事实源）/ docs（PORT-HISTORY、KNOWN-ISSUES、PORT-DIFF、UPSTREAM-TRACK）/ reports
  （四态覆盖清单 + legacy 历史测试报告）/ tests（可复现测试代码）/ scripts（构建与
  依赖安装）/ samples（Demo 案例）
- `README_PYTORCH.md` — 上游 README 保留（另有 `mars/README.orig.md` 备份）
- `mars/samples/` — Demo 案例（原 `hpcc_samples/` 移入：libtorch_demo、
  cpp_extension_cuda_demo 及 bert/dlrm/resnet50/yolov5/LanguageModeling(BERT) 等；
  CMake install 与 makefile.project.mk / project.mk 路径同步更新）
- `mars/reports/legacy/` — 2.0 时代历史测试报告（test_cuda_hpcc 套件等）

## 4. 构建指南

### 4.1 前置（SDK / Python / 工具链）

- HTHPCC SDK 3.10.2.6（`/opt/hpcc`，60/60 deb；htcc 在 `htgpu_llvm/bin`，不在 `bin/`）。
- Python 3.10（conda + venv；**cp310**，上游版本边界见 §1）。
- gcc/g++ 11.4 + make 4.3（Ubuntu 22.04 基线；离线机经 build-essential 依赖闭包安装；
  py3.10 解释器缺 dev 头时需以系统包管理器补齐 pyconfig 头）。
- cp310 构建依赖 wheel 离线 wheelhouse（清单 `mars/DEPS.md`；numpy 锁定 1.26.x
  ——torch 2.0 numpy 互操作为 1.x API）。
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
# 版本注入（PEP 440 本地段 +mars<SDK>）：
export PYTORCH_HPCC_VERSION=3.10.2.6 HPCC_VERSION=3.10.2.6
```

### 4.3 编译器包装目录（cu-bridge）

`CUCC_PATH=$HPCC_PATH/tools/cu-bridge`；PATH 加 `cu-bridge/tools`（nvcc 接口经
cucc 包装器转调 htcc）。`cmake_hpcc` / `make_hpcc` 为 CMake 构建入口。

### 4.4 构建步骤（命令 + 产物）

```bash
bash mars/scripts/build.sh 2.0 <jobs> direct   # 推荐：含产物门禁
# 或直接：python setup.py bdist_wheel
# 产物：dist/torch-2.0.0+mars3.10.2.6-cp310-cp310-linux_x86_64.whl
```

产物硬门槛（防假 PASS）：wheel 存在 + 体积下限（>100MB）+ 名称匹配 + `torch/_C*.so`
存在 + 日志无 `\] Error [0-9]+` + `nm -D` 抽检（hc* 符号在位、mc* 为 0、ldd
缺失 0、libtorch_cuda 实链 hccl）。

### 4.5 内存/资源提示（实机踩坑）

- `MAX_JOBS` 按核数/内存调整（~2GB/job；验证机 128 核 / 2TB）。
- 并行构建务必独立 `CUBRIDGE_HOME`（cu-bridge farm 竞态：make_hpcc PPID≠cmake_mock
  PPID 致 farm 错位、.cu 静默不产 .o）。
- 共享 GPU 争用时驱动 `htccCreateQueueBlock ioctl timeout` 重试自愈，非缺陷。

## 5. 已知问题与规避（实机编译总结）

1. **cu-bridge cmake_hpcc 吞 make 退出码**（BUILD_RC 假 0、wheel 打包旧库）→ 门禁三件：RC + 日志级 `\] Error [0-9]+` 检测 + 关键 .so mtime/内容抽检（build.sh 已内置）。
2. **htcc 不识别源栈 `-mllvm -htgpu-*` 开关** → 已从 cuda.cmake 等移除（头部
   版本检测以 USE_HPCC 门控接管）；可疑开关逐 TU 隔离验证。
3. **设备内建与执行策略命名**：`__builtin_htc_*` / `thrust::hc` 替换口径 +
   kineto 性能剖析走 hcpti 接口。
4. **cpp_extension SDK 头目录**：扩展编译需 hcr/hckl/htsml/hctx 等 SDK 头子目录
   在 include 路径（宿主 g++ TU 需 `$HPCC_PATH/include` 全子目录；排除
   thrust/hctlass——thrust/limits.h 遮蔽系统 limits.h 级联错误）。
5. **torch_cpu 驱动链接**：2.0 cmake 无 `CUDA::cuda_driver` target → 回退直接
   路径链接 cu-bridge libcuda（解析 wcuda* 引用）。
6. **htcc 位置**：`$HPCC_PATH/htgpu_llvm/bin/htcc`（不在 `bin/`，后者为 hpccinfo/hcclras/ht-report 等运行时工具）；`which htcc` 失败 ≠ SDK 缺件。
7. **命名替换误伤**：multicast `mc_` 前缀（mc_addr_）、`mxn` 矩阵术语等自然词 → 保护清单 + 长串优先 + verify 残留扫描 + 专项抽查（本分支另有「驱动命名残留修复」提交留痕）。
8. **gitlink-only 子模块**（占位子模块）→ CMake 配置报子模块不完整；从本地完整对象库重传，`git submodule status` 全量核对。
9. **测试假 token 清理**：`gql_mocks.json` 类测试假 token 已替换为占位符（规避推送保护误报）。

## 6. 验证状态（真卡已完成）

验证环境：Mars GPU 双卡 64GB 离线真卡机（口径见 `mars/ENV.md`），验证轮
2026-12-17。

- ✅ 全量构建：BUILD_RC=0；import torch → `2.0.0+mars3.10.2.6` / cuda True / 2 卡；
  wheel sha256 `52936fc7…`（cp310，345MB）
- ✅ 功能测试 27/27：版本/CUDA 元数据 5、torch.where P0 位精确 4、算子精度 13
  （fp32/fp16，GPU vs CPU）、训练循环 2、checkpoint 位精确 2、autocast 1
- ✅ 分布式 5/5（hccl 双卡，torchrun）：init、all_reduce sum/mean 位精确、
  all_gather、broadcast、双卡训练参数同步
- ✅ test_cuda_hpcc 历史套件 141 项通过（2.0 时代口径；已知失败清单见
  `mars/reports/legacy/`——cuFFT/jiterator/linalg backward/ctc_loss/tf32 conv/
  bessel 32bit 等，多为 2.0 时代上游/工具链口径）
- **测试覆盖明细**：四态覆盖率清单见 `mars/reports/`（ops-coverage.md /
  api-coverage.md，不支持项注明原因）；测试代码见 `mars/tests/`（可复现，
  一键运行）；覆盖率总结同步至 README「功能」节。

## 7. 已知限制 / 边界

- **MHA-BLAS flashattention 后端**：`_scaled_dot_product_mha_blas_cuda` 依赖的
  MHA-BLAS flashattention 后端符号未被当前 SDK libhcblas 导出（nm=0；
  `.hcfb` 数据 blob 无 ELF 导出）。处置：schema 与注册保持、运行时干净
  TORCH_CHECK 报错（实证），引导使用 `F.scaled_dot_product_attention`。
  状态：SDK 能力缺口（待 SDK 导出后转支持）。
- **Python 版本边界**：cp310；py3.12 下 functorch/dynamo C++ 绑定不可编译
  （上游 CPython ≤3.11 ABI 约束）。
- **numpy 1.x 绑定**：torch 2.0 numpy 互操作使用 1.x API（`PyArray_Descr.elsize`
  / `numpy._core` 路径），numpy 2.x 不兼容——构建与运行均锁定 1.26.x。
- **torch.compile / AOTInductor**：支持面不完整（triton 生态包未随核心 wheel
  分发）；eager 主路径不受影响。
- 逐条清单与四态（支持/不支持/初判不支持/转支持）：`mars/reports/` +
  `mars/docs/KNOWN-ISSUES.md`。

## 8. 相关技能

- `mars-hpcc-torch`（本项目移植方法论）/ `mars-hpcc-github`（仓库与发布规范、mars/ 目录规范）/ `mars-hpcc-offline-build`（离线真卡构建）/ `mars-hpcc-convert`（命名迁移 CLI）/ `mars-hpcc-audit`（推送前审计门禁）
- （技能为本地资产，不随仓库推送，仅列名）