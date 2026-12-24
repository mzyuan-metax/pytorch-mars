# PORT-DIFF — 相对上游的差异清单（人可读，main 分支）

> 本分支 = 上游 main（commit `71957e488ba`，version.txt = 2.17.0a0）基线 +
> Mars HTHPCC 适配：系统化命名适配（经 2.15 适配层三方合并继承）+ 构建链对齐 +
> USE_HPCC 设备门控，而非重写。逐文件明细以 git 历史与适配 diff 为准
> （基线提交 `203abb5471a` / 适配提交 `25ed82f08cc` / 构建修复提交至
> `bd4cb2b9b02`）；本文件给复盘导览。

## 1. 命名迁移（源栈命名空间 → hpcc/Mars 目标命名空间）

- 规则：源栈前缀 → 目标前缀的边界感知替换（先长后短 + 词首前缀正则）；完整
  映射表与保护项固化在本地技能 `mars-hpcc-convert`（references/mapping-rules.md，
  不随仓推送，本文件不赘列——mars-hpcc-github §6「迁移规则固化在技能」）。
- **main 线来源**：命名迁移与门控主体经 **2.15 适配层三方合并**注入
  （base=官方 v2.15.0 / ours=官方 main / theirs=2.15 适配树），非对官方 main
  重新逐文件替换。
- **保留项（不变式）**：`torch.cuda` 设备命名空间（CUDA 兼容语义，cu-bridge 呈现
  CUDA 11.6 接口）；`cuda`/`cucc`/`sm_80`/`threadIdx` 等两栈共用 token。
- **保护项（DNR）**：官方测试变量（`macademia` 类）、浮点格式术语（MX_SCALE/
  mxfp4 类）、矩阵术语（mxn 类）、tokenizer 词表自然词——不替换。

## 2. USE_HPCC 设备门控面（main 代表性清单）

| 面 | 位置（代表） | 处置 |
|---|---|---|
| 分布式 nccl2 新后端 | `torch/csrc/distributed/c10d/nccl2/{ProcessGroupNCCL,ProcessGroupNCCLLazy,ShrinkNCCL,ProcessGroupNCCLBackend}.*` | hcclConfig_v21400 缺 2.27+ 字段（commName 等）→ `!USE_HPCC` 门控；HCCL_CONFIG_UNDEF_INT 替换 |
| 分布式 Ops/SDMA | `torch/csrc/distributed/c10d/Ops.cpp` | SDMA impl 扩展至五设备键（CUDA/PrivateUse1/CPU/XPU/MPS）；SDMA 快速路径未移植到 nccl2 新后端（性能面，KNOWN-ISSUES A.10） |
| 对称内存 | `torch/csrc/distributed/c10d/symm_mem/*`、`c10d/nccl_dev_cap.hpp` | 驱动 API 句柄流干净降级、能力宏门控 |
| 算子 opt 路径 | `aten/src/ATen/native/cuda/layer_norm_kernel.cu`、`group_norm_kernel_opt.cuh` | param_t≠T 实例化 `if constexpr` 编译期门控（走标准 kernel）；ubsan 宏与 warp shuffle 恢复 |
| 性能剖析 kineto | `torch/csrc/profiler/kineto/libkineto/{CMakeLists.txt,src/CuptiActivity.h}` | USE_HPCC 传入 kineto 编译定义；CUPTI-12.x 独有 API 字段级降级（hcpti 为 CUPTI ~11.6 世代） |
| 编译器内建 | `torch/headeronly/macros/Macros.h`、DistributionTemplates.h 等 | `__builtin_htc_*`/asm fallback、htcc 上下文包含补齐（10 文件） |
| Inductor/AOTI | `torch/csrc/inductor/{static_launcher,cpp_wrapper,aoti_*}`、`torch/_inductor/hpcc` | TMA/static_launcher 门控与 hpcc 后端接线（支持面不完整，KNOWN-ISSUES A.7） |
| Python 面 | `torch/cuda/__init__.py`、`torch/distributed/distributed_c10d.py`、`torch/utils/cpp_extension.py`、`torch/testing/_internal/*` | 设备/后端探测、cpp_extension SDK 头目录、测试守护 |
| 精度工具 | `torch/hpcc_tools/accuracy/`（2.15 适配层继承） | 算子精度记录/对拍工具（ops.py/record.py/report.py） |

门控改动复核附预处理器配平计数（#if*/#endif 逐文件核对）。

## 3. 构建系统改动

- **构建链**：本分支沿用 `setup.py` + `tools/setup_helpers/{cmake,cmake_utils,env}.py` +
  `tools/build_pytorch_libs.py` 链，对接 cu-bridge `cmake_hpcc`
  （CUCC_CMAKE_ENTRY=2、CUCC_TARGETS=htcore1000）；构建驱动脚本模式同 2.13
  （`hpcc_tools/build_and_run.sh` + `hpcc_tools/env.sh`，历史落位仓库根，
  先于 mars/ 目录规范存在；新移植文件一律入 `mars/`）。
- **版本注入**：`tools/generate_torch_version.py` 读 `PYTORCH_HPCC_VERSION` →
  PEP 440 本地版本段 `+torch<ver>-hpcc<SDK>`（mars 版本标识连字符式口径）；
  wheel 文件名/METADATA 经 PEP 427/440 归一化为点号式 `+torch<ver>.hpcc<SDK>`
  （双口径，KNOWN-ISSUES B.11）。
- **构建门禁**：`mars/scripts/build.sh`（日志级 `\] Error [0-9]+` 检测 + wheel
  内容抽检 + 产物名门禁——cu-bridge 吞退出码对策；产物名期望按归一化点号式）。

## 4. 删除 / 裁剪

- CI 基建：`.github/`（workflows / actions / ISSUE 模板 / probot / dependabot 等）
  与 `.ci/` 全部移除（适配提交部分移除 + 本次规范适配提交
  `ci: remove GitHub governance files` 清剩余；上游 PyTorch CI 不适用移植仓库，
  mars-hpcc-github §0.3 零 CI）。
- 根 `hpcc_samples/` 移入 `mars/samples/`（CMake install 路径同步更新，
  2.13 分支同口径）。
- `torch/hpcc_tools/accuracy` 等移植新增工具保留（继承 2.15 适配层）。

## 5. 移植新增

- `mars/` 目录（本次规范适配引入：README/QUICK_START/ENV/PERF/PROMPT/DEPS/
  docs/reports/tests/scripts/samples/benchmarks）。
- `mars/samples/`（libtorch_demo、cpp_extension_cuda_demo；自 2.13 分支拷入，
  根 `hpcc_samples/` 同内容目录移除）。
- `hpcc_tools/`（构建入口包装，历史落位）；`benchmarks/hpcc_tools/`
  （模型基准运行脚本，继承适配层）。

## 6. 红线清理

- 本次规范适配（2026-12-25）：移除 `.github/`、`.ci/`（零 CI）；全树禁串/
  型号/SDK 版本号审计结论与误报定性见 AGENTS.md §6「审计记录」小节。

## 7. 上游文件保留口径

- 上游 README 保留为 `README_PYTORCH.md` + `mars/README.orig.md`（防覆盖丢失；
  备份对象为当前官方 main README）。
- 上游依赖清单（requirements.txt / setup.py / CMakeLists）保留原位；`mars/DEPS.md`
  为移植新增口径的单一事实源。
- 上游测试套件 `test/` 保留原位；移植验证代码入 `mars/tests/`。
- 上游 AI 政策文件（`CLAUDE.md` / `AI_POLICY.md`）保留原位；`AGENTS.md` 为
  mars 八节版（仓内 mars 版本标识唯一载体）。