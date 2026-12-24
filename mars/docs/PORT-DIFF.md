# PORT-DIFF — 相对上游的差异清单（人可读）

> 本移植 = 系统化命名适配 + 工具链适配 + USE_HPCC 门控，而非重写。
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
| 量化 GEMM | `aten/src/ATen/native/cuda/{GroupMM,ScaledGroupMM}.cu` | fast path `!USE_HPCC` 排除/stub（硬件/SDK 缺口，见 KNOWN-ISSUES） |
| 分布式 | `torch/csrc/distributed/c10d/`（nccl 相关、ProcessGroupNCCL、NCCLUtils） | hccl 映射、能力宏门控（HCCL_VERSION_CODE 与 hcclConfig 版本不一致 → config 字段访问门控） |
| 构建系统 | `caffe2/CMakeLists.txt`（include/链接）、`cmake/`（设备方言）、torch_cpu 链接项 | cu-bridge 编译链对接；torch_cpu 补 CUDA::cuda_driver（cu-bridge libcuda，解析 kineto wcuda* 引用） |
| 性能剖析 | kineto（CUPTI→HCPTI） | hcpti 接口适配 |
| 数学内建 | `__builtin_htc_*`、thrust::hc 执行策略 | 工具链适配 |
| 编译开关 | 基线树残留 `-mllvm -htgpu-*` | htcc 不识别，统一移除 |

门控改动复核附预处理器配平计数（#if*/#endif 逐文件核对）。

## 3. 构建系统改动

- **构建链**：本分支基线树原生具备 `setup.py` + `tools/setup_helpers` 链，对接
  cu-bridge `cmake_hpcc`（CUCC_CMAKE_ENTRY=2、CUCC_TARGETS=htcore1000）。
- **版本注入**：`PYTORCH_HPCC_VERSION` → PEP 440 本地版本段（`torch/version.py`
  生成链）；`torch.version.hpcc` 承载 SDK 版本。
- **构建入口**：`hpcc_tools/build_and_run.sh` + `hpcc_tools/env.sh`（历史落位
  仓库根，先于 mars/ 目录规范存在；新移植文件一律入 `mars/`）。
- **构建门禁**：`mars/scripts/build.sh`（日志级 `\] Error [0-9]+` 检测 + wheel
  内容抽检——cu-bridge 吞退出码对策）。

## 4. 删除 / 裁剪

- CI 基建：`.github/`（workflows/actions/模板/CI pin）、根 `CODEOWNERS`、孤儿
  CI 目录 `.ci/` 与 `.circleci/`（上游 PyTorch CI 不适用移植仓库）——本次规范
  适配（2026-12-24）全部移除（mars-hpcc-github §0.3 零 CI）。

## 5. 移植新增

- `mars/` 目录（本次规范适配引入：README/QUICK_START/ENV/PERF/PROMPT/DEPS/
  docs/reports/tests/scripts/samples/benchmarks）。
- `mars/samples/`（原 `hpcc_samples/` 移入：libtorch_demo、
  cpp_extension_cuda_demo；CMake install 路径同步更新 3 处）。
- `hpcc_tools/`（构建入口包装，历史落位）。

## 6. 红线清理（本次规范适配，2026-12-24，本分支）

- 全树禁串扫描（厂商/源栈标识与 GPU 型号，子串级、大小写不敏感）：
  **源码注释无残留（扫描确认）**。
- 已知误报保留不改：flake8 lint 适配器的占位错误码行、vulkan VMA 统计函数名、
  上游 RDMA 能力字段名——均在审计脚本误报过滤清单内（脚本头部注释）。
- 本分支清理项 = **CI 治理文件移除**（.github/、CODEOWNERS、孤儿 CI 目录
  .ci/ 与 .circleci/、third_party 内 kineto/gloo 随带上游 .github/）
  + **samples 归位**（hpcc_samples/ → mars/samples/）+ **README 重写**（旧版含
  SDK 版本号与镜像名，重写后中性口径）。
- 清理均为元数据/文档层面，不改运行语义。

## 7. 上游文件保留口径

- 上游 README 保留为 `README_PYTORCH.md` + `mars/README.orig.md`（防覆盖丢失）。
- 上游依赖清单（requirements.txt / setup.py / CMakeLists）保留原位；`mars/DEPS.md`
  为移植新增口径的单一事实源。
- 上游测试套件 `test/` 保留原位；移植验证代码入 `mars/tests/`。