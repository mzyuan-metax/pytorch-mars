# PORT-DIFF — 相对上游的差异清单（人可读）

> 本移植 = 系统化命名适配 + 构建链对齐 + USE_HPCC 门控，而非重写。
> 逐文件明细以 git 历史与适配 diff 为准；本文件给复盘导览。

## 1. 命名迁移（源栈命名空间 → hpcc/Mars 目标命名空间）

- 规则：源栈前缀 → 目标前缀的边界感知替换（先长后短 + 词首前缀正则）；完整
  映射表与保护项固化在本地技能 `mars-hpcc-convert`（references/mapping-rules.md，
  不随仓推送，本文件不赘列——mars-hpcc-github §6「迁移规则固化在技能」）。
- **保留项（不变式）**：`torch.cuda` 设备命名空间（CUDA 兼容语义，cu-bridge 呈现
  CUDA 11.6 接口）；`cuda`/`cucc`/`sm_80`/`threadIdx` 等两栈共用 token。
- **保护项（DNR）**：官方测试变量（`macademia` 类）、浮点格式术语（MX_SCALE/
  mxfp4 类）、矩阵术语（mxn 类）、tokenizer 词表自然词——不替换。

## 2. USE_HPCC 设备门控面（代表性清单）

| 面 | 位置（代表） | 处置 |
|---|---|---|
| 量化 GEMM | `aten/src/ATen/native/cuda/{GroupMM,ScaledGroupMM,int4mm}.cu` | fast path `!USE_HPCC` 排除/stub；int4mm hctlass 实做（USE_HPCC 分支） |
| 分布式 | `torch/csrc/distributed/c10d/`（nccl.cpp、nccl_dev_cap.hpp、ProcessGroupNCCL*、Ops.cpp、AsyncMM.cu、symm_mem/*） | hccl 映射、能力宏门控（NCCL_HAS_*）、symm_mem stub/干净降级、SDMA 注册 |
| 对称内存 | `c10/cuda/CUDACachingAllocator.cpp`、symm_mem CUDA 后端 | 驱动 API 句柄流干净降级 |
| 注意力 | `aten/src/ATen/native/transformers/cuda/attention.cu` | fa_hpcc_api 非量化路径；量化 FA3-requires stub 保注册 |
| 构建系统 | `caffe2/CMakeLists.txt`（include/链接）、`cmake/public/cuda.cmake`（设备方言 C++17）、`torch/CMakeLists.txt`（`_C.so` 非 SKBUILD install） | cu-bridge 编译链对接 |
| 性能剖析 | kineto（CUPTI→HCPTI） | hcpti 接口适配 |
| 数学内建 | `__builtin_htc_*`、thrust::hc 执行策略 | 工具链适配 |

门控改动复核附预处理器配平计数（#if*/#endif 逐文件核对）。

## 3. 构建系统改动

- **2.15 线**：上游迁移至 PEP 517/scikit-build-core；本移植恢复 2.13 时代
  `setup.py` + `tools/setup_helpers/{cmake,cmake_utils,env}.py` +
  `tools/build_pytorch_libs.py` 链，对接 cu-bridge `cmake_hpcc`
  （CUCC_CMAKE_ENTRY=2、CUCC_TARGETS=htcore1000）。
- **`_C.so` install 规则**：`torch/CMakeLists.txt` 增加非 SKBUILD `else()` 规则
  （否则 setuptools 路径 wheel 缺 `torch/_C*.so`）。
- **版本注入**：`PYTORCH_HPCC_VERSION` → PEP 440 本地版本段（`torch/version.py`
  生成链）；`torch.version.hpcc` 承载 SDK 版本。
- **构建入口**：`hpcc_tools/build_and_run.sh` + `hpcc_tools/env.sh`（历史落位
  仓库根，先于 mars/ 目录规范存在；新移植文件一律入 `mars/`）。
- **构建门禁**：`mars/scripts/build.sh`（日志级 `\] Error [0-9]+` 检测 + wheel
  内容抽检——cu-bridge 吞退出码对策）。

## 4. 删除 / 裁剪

- CI 基建：`.github/workflows`、`.github/actions`、`ci_commit_pins`、`ci_configs`、
  `.ci/` 等（上游 PyTorch CI 不适用移植仓库）；**本次规范适配（2026-12-24）进一步
  移除全部 `.github/` 与根 `CODEOWNERS`**（mars-hpcc-github §0.3 零 CI）。
- 2.15：torchcomms/nccl2 opt-in 后端相关分支编译排除（树内仅 CI pin，无运行面）。

## 5. 移植新增

- `mars/` 目录（本次规范适配引入：README/QUICK_START/ENV/PERF/PROMPT/DEPS/
  docs/reports/tests/scripts/samples/benchmarks）。
- `mars/samples/`（原 `hpcc_samples/` 移入：libtorch_demo、
  cpp_extension_cuda_demo；CMake install 路径同步更新）。
- `hpcc_tools/`（构建入口包装，历史落位）。

## 6. 红线清理（本次规范适配，2026-12-24，本分支）

- 源码注释中残留的厂商栈标识与 GPU 型号字样改写为中性技术口径：
  `aten/src/ATen/native/cuda/{GroupMM,ScaledGroupMM,int4mm}.cu`、
  `aten/src/ATen/native/transformers/cuda/attention.cu`、
  `torch/csrc/distributed/c10d/{Ops.cpp,ProcessGroupNCCL.hpp,cuda/AsyncMM.cu,
  symm_mem/CUDASymmetricMemory.cu,symm_mem/CUDASymmetricMemoryOps.cu}`、
  `caffe2/CMakeLists.txt`、`cmake/public/cuda.cmake`。
- 其余分支的同类清理（如 2.6 `torch/_inductor/cpp_builder.py`、2.4
  `.dockerignore`/`hpcc_tools/BUCK.oss`、2.0 测试报告 CSV）在对应版本分支记录。
- 清理均为注释/元数据层面，不改运行语义。

## 7. 上游文件保留口径

- 上游 README 保留为 `README_PYTORCH.md` + `mars/README.orig.md`（防覆盖丢失）。
- 上游依赖清单（requirements.txt / setup.py / CMakeLists）保留原位；`mars/DEPS.md`
  为移植新增口径的单一事实源。
- 上游测试套件 `test/` 保留原位；移植验证代码入 `mars/tests/`。
