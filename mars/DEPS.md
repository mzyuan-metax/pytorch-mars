# DEPS — 依赖清单（单一事实源）

> pytorch-mars 为 C++/混合项目，依赖清单以本文件为准（mars-hpcc-github §6A.6）。
> 上游已有依赖清单（requirements.txt / setup.py / CMakeLists）保留在原位；
> 本文件只收录本项目新增口径。依赖模块版本号保留 SDK 版本（§5.2 例外③）。
> 离线安装：`bash mars/scripts/install_deps.sh <wheelhouse目录>`。

## 1. 平台与 SDK

| 依赖 | 版本 | 说明 |
|---|---|---|
| HTHPCC SDK（hpcc） | 3.10.2.6 | `/opt/hpcc`；含 htcc 编译器（htgpu_llvm/bin）、cu-bridge（tools/cu-bridge）、hccl/hcdnn/hcblas/hcfft/hcpti/htsml 全套库 |
| GPU 驱动（KMD） | 3.100.2 | 与 SDK 同代；`/dev/htcd` 设备节点（video 组） |
| Mars GPU | htcore1000 档 | 验证环境 2× 64GB HBM2e |

## 2. 宿主工具链

| 依赖 | 版本 | 说明 |
|---|---|---|
| gcc / g++ | 11.4.0 | Ubuntu 22.04 (jammy)；宿主侧 C++20（经 -Xcompiler 透传），设备侧 C++17 |
| make | 4.3 | USE_NINJA=0 口径 |
| Python | 3.10（cp310） | 构建与运行；venv 隔离（构建/测试分离）。上游版本边界：torch 2.0 官方支持 Python ≤3.11（functorch/dynamo C++ 绑定为 CPython ≤3.11 内部 ABI，py3.12 不可编译） |

## 3. 构建依赖（离线 wheelhouse，cp310）

类别清单如下；本分支 cp310 wheelhouse 的具体版本以真机 wheelhouse 为准
（`sha256sum -c` 校验）：

| 依赖 | 版本 | 说明 |
|---|---|---|
| numpy | （以 wheelhouse 为准） | 构建期 + 运行期 |
| cmake | （以 wheelhouse 为准） | 构建 |
| ninja | （wheelhouse 内） | USE_NINJA=1 时可选 |
| setuptools | （以 wheelhouse 为准） | setup.py 构建链 |
| pyyaml / requests | （wheelhouse 内） | 构建脚本 |
| mkl-include / mkl-static | （以 wheelhouse 为准） | BLAS 头/静态库 |
| typing-extensions / sympy / networkx / filelock / fsspec / psutil / jinja2 | （wheelhouse 内） | 构建与运行期依赖 |

> torch wheel 自身运行无额外 Python 依赖（torch 包自足）；`HPCC_PATH` 为
> 运行时部署契约（未设置则 CPU 回退）。

## 4. 运行期（真机）

| 依赖 | 说明 |
|---|---|
| libhccl.so / libhcdnn.so / libhcblass.so / libhcpti.so | SDK 运行时库（LD_LIBRARY_PATH 含 $HPCC_PATH/lib） |
| ompi（$HPCC_PATH/ompi） | USE_MPI 关闭时不参与链接，保留环境口径 |
| 可选生态 | triton-mars / flash-attention-mars 等兄弟仓库（torch.compile/FA 加速场景；不随核心 wheel 分发，见 AGENTS.md §7） |
