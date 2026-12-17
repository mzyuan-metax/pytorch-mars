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

### 3.1 代码准备

拉取代码后需要先同步 submodule（在仓库根目录执行，仓库根即源码树根目录）：

```shell
git submodule sync
git submodule update --init --recursive
```

### 3.2 编译环境

本工程借助 [cuBridge](https://gitee.com/p4ul/cu-bridge) 项目以最小成本完成 Mars PyTorch 的构建，开始构建前用户需要参考 cuBridge 文档准备好 cuBridge 使用环境（镜像环境中已配置）。

本发布 wheel 为 **Python 3.12（cp312）** 构建；本发布的实际构建/验证环境为 **Ubuntu 22.04.5 LTS（Jammy，主机直编，gcc/g++ 11.4.0）+ conda Python 3.12.11**（§1 推荐的 24.04 镜像为运行镜像，不与构建验证环境绑定）。在线环境执行构建脚本时会通过 pip 源拉取安装相关依赖 python 包，请确保网络可用；**离线环境**可预置依赖 wheel 目录并以 `pip install --no-index --find-links <dir>` 方式先行安装（本发布即采用离线依赖构建验证）。

构建资源需求：磁盘 ≥40 GB；每编译 job 约 2 GB 内存（`--max_jobs` 按机器核数/内存调整）。

#### 3.2.1 镜像环境（推荐）

获取镜像进入容器后：

- 检查 hpcc sdk 环境

  进入容器后，确保 hc_runtime.h/libhcruntime.so、hcdnn.h/libhcdnn.so、hccl.h/libhccl.so 存在。这几个文件分别对应 hpcc sdk 中运行时库、数学库和通信库。

  ![hpcc-sdk环境检查](./docs/source/_static/img/hpcc-sdk.png "hpcc-sdk环境检查")

- 检查 cu-bridge 基础环境

  cu-bridge 是 PyTorch 源码构建中的重要组件，镜像中已经预装了 cu-bridge 基础环境，如下图所示，请确保 /opt/hpcc/tools/ 下 cu-bridge 目录的存在。

  ![cu-bridge环境检查](./docs/source/_static/img/cu-bridge.png "cu-bridge环境检查")

- python 环境检测

  镜像内自带 python 环境，可以通过以下命令获得版本号信息，确认 python 可用。

    ``` shell
  python --version
    ```

### 3.3 编译

在仓库根目录执行：

``` shell
bash hpcc_tools/build_and_run.sh  \
    --hpcc_path /opt/hpcc/             \  # 指定安装的 Mars 软件栈
    --py_setup_cmd bdist_wheel         \  # 生成安装包，也可以使用 --py_setup_cmd install 在构建成功后直接安装到当前 Python 环境
    --max_jobs $(nproc)                   # 并行编译任务数
```

更多选项可以参考：

```shell
bash hpcc_tools/build_and_run.sh --help
```

进行构建。构建成功后，在仓库根目录的 `dist/` 目录下找到 wheel 包安装文件（用 `--dst_wheel_dir_path <dir>` 可另行复制指定目录）：

```shell
dist/torch-2.13.0+mars3.10.2.6-cp312-cp312-linux_x86_64.whl
```

说明：

- 脚本内部自动设置构建口径 `CUCC_CMAKE_ENTRY=2`、`CUCC_TARGETS=htcore1000`（Mars X201 目标架构），并经 cu-bridge 提供 CUDA 兼容编译链。
- 版本后缀机制：`PYTORCH_HPCC_VERSION`（默认 3.10.2.6）注入为本地版本段 `+mars<版本>`，与官方参照包命名规则一致。
- 本发布 wheel 即以下述方式从源码构建并验证：离线依赖（pip_deps 47 包）+ `hpcc_tools/build_and_run.sh --py_setup_cmd bdist_wheel`；构建产物通过版本命名/导入冒烟/符号对照/算子与框架测试全链验证。

安装与验证（离线环境示例）：

```shell
pip install --no-index --no-deps dist/torch-2.13.0+mars3.10.2.6-cp312-cp312-linux_x86_64.whl
python -c "import torch; assert torch.__version__ == '2.13.0+mars3.10.2.6'; print(torch.ones(2).cuda())"
```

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
