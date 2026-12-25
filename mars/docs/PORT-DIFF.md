# PORT-DIFF — 相对上游的差异清单（人可读，2.14 分支）

> 本分支 = 上游 v2.14.0（基线提交 `da3d98745c4`，version.txt = 2.14.0a0，
> 上游约定）基线 + Mars HTHPCC 适配：2.13 适配层三方合并（theirs=2.13 适配树，
> 44 冲突全人工解决）+ 构建链恢复对齐 + USE_HPCC 设备门控 + 2.14 线构建修复，
> 而非重写。逐文件明细以 git 历史与适配 diff 为准（基线提交 `da3d98745c4` /
> 适配提交 `1ccbc7bffa3` / 构建修复提交至 `0343b789025`）；本文件给复盘导览。

## 1. 命名迁移（源栈命名空间 → hpcc/Mars 目标命名空间）

- 规则：源栈前缀 → 目标前缀的边界感知替换（先长后短 + 词首前缀正则）；完整
  映射表与保护项固化在本地技能 `mars-hpcc-convert`（references/mapping-rules.md，
  不随仓推送，本文件不赘列——mars-hpcc-github §6「迁移规则固化在技能」）。
- **本分支来源**：命名迁移与门控主体经 **2.13 适配层三方合并**注入
  （theirs=2.13 适配树；base 侧为官方 v2.14.0 源码树），非对官方 v2.14.0
  重新逐文件替换。
- **保留项（不变式）**：`torch.cuda` 设备命名空间（CUDA 兼容语义，cu-bridge 呈现
  CUDA 11.6 接口）；`cuda`/`cucc`/`sm_80`/`threadIdx` 等两栈共用 token。
- **保护项（DNR）**：官方测试变量（`macademia` 类）、浮点格式术语（MX_SCALE/
  mxfp4 类）、矩阵术语（mxn 类）、tokenizer 词表自然词——不替换。

## 2. USE_HPCC 设备门控面（2.14 代表性清单）

| 面 | 位置（代表） | 处置 |
|---|---|---|
| 量化 GEMM | `aten/src/ATen/native/cuda/{GroupMM,ScaledGroupMM,int4mm}.cu` | fast path `!USE_HPCC` 排除/stub；int4mm hctlass 实做（2.13 适配层继承） |
| 分布式传统后端 | `torch/csrc/distributed/c10d/`（nccl.cpp、ProcessGroupNCCL*、Ops.cpp、symm_mem/*） | hccl 映射、能力宏门控、symm_mem stub/干净降级、SDMA 注册（2.13 适配层继承） |
| 分布式 nccl2 新后端（2.14 新增） | `torch/csrc/distributed/c10d/nccl2/*` | 上游新后端引用 NCCL 2.27+/2.28+/2.29+ API 与 config 字段，hccl 缺失 → `!defined(USE_HPCC)` 门控或映射 hccl 对应物（HCCL_CONFIG_UNDEF_INT / hcclMaxRedOp）；KNOWN-ISSUES A.10 |
| 性能剖析 kineto（2.14 新增） | kineto（gitlink pin `15f4784a`）：libkineto CMakeLists、CuptiActivity.h / CuptiActivityProfiler.cpp、kineto_shim.cpp | USE_HPCC 传入 kineto 编译定义（KINETO_DEFINITIONS 传播）；CUPTI 12.x 世代字段级降级（hcpti 为 CUPTI ~11.6 世代：cudaEventId 占位、哨兵值、barrier 门控）；GRAPH_TRACE 引用移除；嵌套依赖 fmt/googletest/json/dynolog 按 pin 物化；KNOWN-ISSUES B.10/B.11 |
| Inductor/AOTI TMA（2.14 新增） | `torch/csrc/inductor/static_launcher/cuda.cpp` | TMA 描述符路径（case 'M'，CUtensorMap）`!defined(USE_HPCC)` 门控 + 调用点干净报错（移植 main 同款门控）；KNOWN-ISSUES A.11 |
| 注意力 dtype 表（2.14 新增） | `aten/src/ATen/native/transformers/cuda/sdp_utils.cpp` | c10::array_of 缺失（2.15+ 工具）→ std::array；KNOWN-ISSUES B.12 |
| c10 分派宏（2.14 新增） | c10 DynamicCast / DispatchKeyExtractor | 上游 2.14 将 fetch_and_cast case 宏改非限定 → hpcc 专用限定宏 FETCH_AND_CAST_CASE_HPCC / CAST_AND_STORE_CASE_HPCC（含 without-assert 变体）；三方合并 hunk 边界丢括号修复；KNOWN-ISSUES B.13 |
| 构建系统 | `caffe2/CMakeLists.txt`（include/链接）、`cmake/public/cuda.cmake`（设备方言 C++17） | cu-bridge 编译链对接（2.13 适配层继承） |

门控改动复核附预处理器配平计数（#if*/#endif 逐文件核对）。

## 3. 构建系统改动

- **构建链**：本分支沿用 `setup.py` + `tools/setup_helpers/{cmake,cmake_utils,env}.py` +
  `tools/build_pytorch_libs.py` 链，对接 cu-bridge `cmake_hpcc`
  （CUCC_CMAKE_ENTRY=2、CUCC_TARGETS=htcore1000）。
- **版本注入**：`tools/generate_torch_version.py` 的 `PYTORCH_HPCC_VERSION` 分支 →
  version.txt + `+torch<ver>-hpcc<SDK>`（连字符式 mars 标识）；wheel 文件名 /
  METADATA 经 PEP 427/440 归一化为点号式 `+torch2.14.0a0.hpcc3.10.2.6`
  （双口径并记，见 AGENTS.md §1）。
- **构建入口**：`hpcc_tools/build_and_run.sh` + `hpcc_tools/env.sh`（历史落位
  仓库根，先于 mars/ 目录规范存在；新移植文件一律入 `mars/`）。
- **构建门禁**：`mars/scripts/build.sh`（产物名门禁按归一化点号式
  `+torch<ver>.hpcc<SDK>` 校验 + 日志级 `\] Error [0-9]+` 检测 + wheel 名称/
  体积/`_C.so` 抽检——cu-bridge 吞退出码对策）。

## 4. 删除 / 裁剪

- CI 基建：`.github/`（workflows / scripts / ISSUE 模板等全部）、`.ci/`、根
  `CODEOWNERS` 移除（零 CI，mars-hpcc-github §0.3；本规范适配提交
  `ci: remove GitHub governance files`）。**third_party/ 子模块 gitlink 不动**。
- `scripts/codeowners/`（上游工具生成物，非活跃治理配置）按源码原始结构保留
  （§6A.1；如审计名面命中按误报定性，见 AGENTS.md §6 审计记录）。
- 2.13 的 `accuracy_test.py` / `stability_test.py`（G2 深度套件脚本）不随本分支
  分发（2.14 验证口径未含、未重跑，避免孤儿脚本；G2 口径见 2.13 分支）。

## 5. 移植新增

- `mars/` 目录（README / QUICK_START / ENV / PERF + benchmarks / PROMPT / DEPS /
  docs / reports / tests / scripts / samples）。
- `mars/samples/`（原 `hpcc_samples/` 移入：libtorch_demo、
  cpp_extension_cuda_demo；CMake install 路径同步更新）。
- `hpcc_tools/`（构建入口包装，历史落位）。
- `mars/tests/` 仅保留 functional_test.py + dist_test.py（2.14 验证口径；
  文件头注明运行条件与 2026-12-25 远程实跑结论）。

## 6. 红线清理

- 本分支源码树继承 2.13 适配层的红线清理结果（注释级清理 8 文件，明细见
  2.13 分支 PORT-DIFF §6）；规范文档落地前的全树审计结论见 AGENTS.md §6
  「审计记录」小节。
- 清理均为注释/元数据层面，不改运行语义。

## 7. 上游文件保留口径

- 上游 README 保留为 `README_PYTORCH.md` + `mars/README.orig.md`（官方 v2.14.0
  README，防覆盖丢失）。
- 上游依赖清单（requirements.txt / setup.py / CMakeLists）保留原位；`mars/DEPS.md`
  为移植新增口径的单一事实源。
- 上游测试套件 `test/` 保留原位；移植验证代码入 `mars/tests/`。
