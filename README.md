本工程在 PyTorch 2.13.0 的基础上增加了对 Mars GPU 的支持：基于官方 PyTorch v2.13.0 源码，适配 Mars HTHPCC 软件栈（hpcc SDK 3.10.2.6、编译器 htcc、通信库 hccl、cu-bridge CUDA 兼容层），并已在 Mars X201 GPU 上完成构建、算子精度、框架测试与质量门禁的全链验证。

> **当前发布版本**：`2.13.0+mars3.10.2.6`（分支 `2.13`，tag `2.13.0-mars3.10.2.6`）
> **产物**：`torch-2.13.0+mars3.10.2.6-cp312-cp312-linux_x86_64.whl`（Python 3.12 / Linux x86_64）
> **验证状态**：G0–G4 全链验证通过——构建版本命名与官方参照包精确一致；算子精度 445 PASS / 0 FAIL；框架测试 152/152 通过（P0/P1 100%）；质量门禁三方签署批准、无否决项。功能覆盖与已知缺口见 [§4](#4-发布状态与功能覆盖)。

## 1 获取构建和运行镜像

构建和运行需要首先完成 Mars 软件栈的环境准备，包括驱动，编译器和算子库，推荐直接前往 Mars 开发者社区下载 pytorch 镜像（例如 hpcc-pytorch:3.10.2.6-torch2.13-py312-ubuntu24.04-amd64），镜像中已经集成了 Mars 软件栈基础环境。

加载镜像时请额外指定 "--device=/dev/dri --device=/dev/htcd --group-add video" 选项，否则在容器内无法使用 Mars GPU。

## 2 基本环境检查

运行前需要设置环境变量（镜像环境中已设置；源码树内也提供 `hpcc_tools/env.sh` 可直接 source）：

```shell
export HPCC_PATH=/opt/hpcc
export LD_LIBRARY_PATH=${HPCC_PATH}/lib:${HPCC_PATH}/htgpu_llvm/lib:${HPCC_PATH}/ompi/lib:${LD_LIBRARY_PATH}
```

然后执行：

```shell
python -c "import torch; print(torch.ones(2).cuda())"
```

会得到如下打印输出：

```shell
tensor([1., 1.], device='cuda:0')
```

表明基本环境检查通过。

> 说明：Mars 栈保留 PyTorch 的 `torch.cuda` 设备命名空间（CUDA 兼容语义），上述命令中的 `.cuda()` 是标准 PyTorch API 用法；底层设备栈为 hpcc（编译器 htcc、通信库 hccl）。

## 3 源码编译

本节给出完整、可复现的编译过程（本发布 wheel 即按此流程在 Mars X201 真卡机、离线环境下构建并通过全链验证）。

### 3.1 代码准备

拉取代码后需要先同步 submodule（在仓库根目录执行，仓库根即源码树根目录）：

```shell
git submodule sync
git submodule update --init --recursive
```

> 离线环境提示：若个别子模块目录为空（仅 gitlink 占位），需以完整对象库离线填充（无法联网克隆），否则 CMake 配置阶段会报子模块不完整。

### 3.2 编译环境（前置条件）

本工程借助 [cuBridge](https://gitee.com/p4ul/cu-bridge) 项目以最小成本完成 Mars PyTorch 的构建：cu-bridge 提供 CUDA 兼容编译链（`nvcc` 接口经 cu-bridge 的 `cucc` 包装器转调 Mars 设备编译器 `htcc`），开始构建前需参考 cuBridge 文档准备好使用环境（镜像环境中已配置）。

前置条件清单：

| 项 | 要求 | 本发布验证环境 |
|---|---|---|
| 操作系统/编译器 | Linux x86_64；gcc/g++ 与 make（build-essential） | Ubuntu 22.04.5 LTS（Jammy）、gcc/g++ 11.4.0、make 4.3 |
| Python | **3.12（cp312）**——本发布 wheel 对应 Python 3.12 | conda Python 3.12.11（venv 隔离） |
| Mars 软件栈 | hpcc SDK 3.10.2.6（含 htcc 编译器、cu-bridge、hccl） | `/opt/hpcc`（SDK 60/60 deb 完整） |
| 磁盘 | ≥40 GB（构建中间产物） | 604 GB 可用 |
| 内存 | 每编译 job 约 2 GB（`--max_jobs` 按核数/内存调整） | 2 TB（128 核） |

环境变量（构建与运行共用；镜像环境已内置，裸机环境需显式设置，或 `source hpcc_tools/env.sh`）：

```shell
export HPCC_PATH=/opt/hpcc
export PATH=${HPCC_PATH}/htgpu_llvm/bin:${HPCC_PATH}/tools/cu-bridge/tools:${HPCC_PATH}/bin:${PATH}   # htcc 位于 htcuda_llvm/bin
export LD_LIBRARY_PATH=${HPCC_PATH}/lib:${HPCC_PATH}/ompi/lib:${LD_LIBRARY_PATH}
```

构建依赖（Python 包）安装——在线环境由构建脚本经 pip 源自动安装；**离线环境**预置依赖 wheel 目录后手动离线安装（本发布采用此方式，依赖 47 个 cp312 wheel）：

```shell
python -m pip install --no-index --find-links <依赖目录> \
    numpy==2.2.6 cmake==3.31.10 ninja setuptools==81.0.0 pyyaml requests \
    mkl-include==2024.0.0 mkl-static==2024.0.0 typing-extensions sympy networkx filelock fsspec optree psutil jinja2
```

#### 3.2.1 镜像/SDK 环境检查（文字版）

构建前逐项确认 Mars 软件栈就绪（以下命令以 `HPCC_PATH=/opt/hpcc` 为例）：

- **hpcc SDK 三类库文件**——运行时库、数学库、通信库（注意头文件位于各自子目录）：

  ```shell
  ls ${HPCC_PATH}/include/hcr/hc_runtime.h  ${HPCC_PATH}/lib/libhcruntime.so   # 运行时
  ls ${HPCC_PATH}/include/hcdnn/hcdnn.h     ${HPCC_PATH}/lib/libhcdnn.so        # 数学
  ls ${HPCC_PATH}/include/hccl.h            ${HPCC_PATH}/lib/libhccl.so         # 通信
  ```

- **编译器 htcc**（位于 `htgpu_llvm/bin`，不在 `bin/`；`bin/` 为 hpccinfo/hcclras/ht-report 等运行时工具）：

  ```shell
  ${HPCC_PATH}/htgpu_llvm/bin/htcc --version
  ```

- **cu-bridge 基础环境**——确保 `/opt/hpcc/tools/` 下存在 `cu-bridge` 目录（bin/cmake_module/include/lib 齐备）：

  ```shell
  ls -d ${HPCC_PATH}/tools/cu-bridge && ls ${HPCC_PATH}/tools/cu-bridge/
  ```

- **Python 环境**：

  ```shell
  python --version   # 应为 Python 3.12.x
  ```

### 3.3 编译

在仓库根目录执行构建脚本（本发布验证所用命令；`hpcc_tools/build_and_run.sh` 为官方构建入口，内部自动完成编译链与环境配置）：

```shell
bash hpcc_tools/build_and_run.sh \
    --hpcc_path /opt/hpcc/ \
    --py_setup_cmd bdist_wheel \
    --max_jobs $(nproc)
```

常用选项（`--help` 查看全部）：

| 选项 | 说明 |
|---|---|
| `--hpcc_path <dir>` | Mars 软件栈安装路径（默认 /opt/hpcc） |
| `--py_setup_cmd <install\|bdist_wheel>` | `bdist_wheel` 生成 wheel；`install` 构建后直接安装到当前 Python 环境 |
| `--max_jobs <N>` | 并行编译任务数（约 2 GB 内存/job） |
| `--dst_wheel_dir_path <dir>` | wheel 产出后另复制到指定目录 |
| `--enable_ninja <0\|1>` | ninja 加速（默认 0，与官方验证路径一致） |
| `--build_type <debug\|release>` | 构建类型（本发布为 release） |

**编译链与构建口径**（脚本内部自动设置，了解即可）：

- cu-bridge 提供 CUDA 兼容编译链：`nvcc` 接口 → cu-bridge `cucc` 包装器 → `htcc` 设备编译器；CMake 入口 `CUCC_CMAKE_ENTRY=2`。
- 目标架构 `CUCC_TARGETS=htcore1000`（Mars X201；可用 `PYTORCH_BUILD_ARCH` 覆盖）。
- 设备侧 C++ 标准 17（cu-bridge 呈现 CUDA 11.6，CMake 对 11.x 编译器方言上限 C++17）、宿主侧 C++20（经 `-Xcompiler -std=c++20` 透传）。
- CUDA 接口版本 11.6（cu-bridge）、cuDNN 8.4（卷积走 v7 路径）——与官方参照包接口一致。
- **版本后缀机制**：环境变量 `PYTORCH_HPCC_VERSION`（默认 3.10.2.6）经 `tools/generate_torch_version.py` 注入本地版本段 `+mars<版本>`（基础版本号来自仓库根 `version.txt`=2.13.0），产物命名与官方参照包规则精确一致。

**排障提示**（本发布构建验证中实际遇到并解决）：

- 若报缺少 SDK 头文件（如 `hc_runtime_types.h`）：该头位于 `${HPCC_PATH}/include/hcr/` 子目录，宿主编译器 include 路径需覆盖 SDK include 全部子目录——`export CPLUS_INCLUDE_PATH=${HPCC_PATH}/include:${HPCC_PATH}/include/hcr:${CPLUS_INCLUDE_PATH}`（htcc 有内置路径兜底，宿主 g++ 编译 TU 时需要）。
- 若子模块为空（gitlink-only）导致 CMake 配置失败：见 §3.1 离线提示。

### 3.4 构建产物、安装与验证

构建成功后，产物位于仓库根目录 `dist/`（或 `--dst_wheel_dir_path` 指定目录）：

```shell
dist/torch-2.13.0+mars3.10.2.6-cp312-cp312-linux_x86_64.whl   # 约 285 MB
```

安装（离线环境，`--no-deps` 避免触网；运行依赖按 PyTorch 官方 requirements 另行就位）与验证：

```shell
# 安装
python -m pip install --no-index --no-deps dist/torch-2.13.0+mars3.10.2.6-cp312-cp312-linux_x86_64.whl

# 版本与 GPU 冒烟
python -c "import torch; assert torch.__version__ == '2.13.0+mars3.10.2.6'; print(torch.__version__)"
python -c "import torch; print(torch.cuda.is_available()); print(torch.ones(2).cuda())"
```

预期输出 `2.13.0+mars3.10.2.6`、`True`、`tensor([1., 1.], device='cuda:0')`。

> 本发布 wheel 的构建验证记录：离线依赖安装 → 构建（硬门槛核验）→ 导入冒烟（version/cuda 11.6/cudnn 8401）→ 符号对照官方参照 → 算子精度 445 PASS/0 FAIL → 框架测试 152/152，全链证据见团队迁移报告（migration-report.md，团队内部交付物）。

## 4 发布状态与功能覆盖

### 4.1 验证摘要（G0–G4）

| 维度 | 结果 |
|---|---|
| 构建与版本命名（CA-1） | 通过：`torch-2.13.0+mars3.10.2.6-cp312-cp312-linux_x86_64.whl`，与官方参照包命名规则精确一致（hpcc 3.10.2.6 / cuda 接口 11.6） |
| 算子精度（G2） | 445 PASS / 0 FAIL（78 算子 × fp32/fp16/bf16 × S/M，TF32 关闭）；稳定性全 PASS（含双卡与 hccl 分布式） |
| 框架测试（G3） | 152/152 通过；P0 102/102、P1 50/50；覆盖率 C2 52.19%、C3 98.8%；框架缺陷 0 |
| 一致性（G4） | 与官方参照 wheel 对照：torch.ops schema 4362=4362 全等；质量门禁三方签署批准、无否决项 |

### 4.2 功能亮点与已知缺口（文档化）

- **int4mm 适配（净新增益，超参照基线）**：官方参照包的 int4mm（`_weight_int4pack_mm` 等）本身即缺口（运行时报错不可用）；本工程在 Mars hctlass 栈上完成 W4A16 int4mm 实做（`hctlassGemmScale` WQUANT4 groupwise），Mars X201 真卡 G2 验证 24/24 通过（以 CPU 参考实现为唯一 ground truth）。限制：`qGroupSize ≤ 128`（更大值运行时干净报错）。
- **GroupMM（bf16 grouped mm）**：fallback 路径可用（per-group 计算，数值正确、性能低于 fast path）；bf16 fast path 为 SDK 3.10.2.6 能力缺口（hctlassContiguousGroupedGemm 不支持 bf16×bf16），已文档化。
- **fp8×fp8 家族（RowwiseScaledMM / ScaledGroupMM）**：Mars 硬件不支持 fp8×fp8（上游为 sm90 专用路径），已文档化；调用时干净报错、不影响其他功能。
- **AsyncMM（async_input_mm 等对称内存异步算子）**：深绑 sm90 TMA warp-specialized 架构，Mars X201（sm80）无法承载；hccl 亦无 NCCL 风格细粒度 chunk-signal/wait 原语。平台/架构限制，已文档化，待 Mars 栈成熟。
- **torch.compile / AOTInductor**：支持面不完整（triton 生态包未随核心 wheel 分发）；核心 eager 训练/推理主路径不受影响。

> 以上缺口的根因分析、处置决策与验证证据详见团队迁移报告（migration-report.md §15/§17，团队内部交付物）。
