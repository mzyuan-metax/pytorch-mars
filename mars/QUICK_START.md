# QUICK_START — pytorch-mars 编译 / 验证 / 运行

根目录 README 的「编译 / 验证 / 运行」三节只保留可复制代码块；完整步骤、
环境、注意事项与排错统一在本文件。环境事实快照（SDK/驱动/工具链版本、
wheelhouse）见 [ENV.md](ENV.md)；依赖清单见 [DEPS.md](DEPS.md)。

> **2.16 线状态**：代码移植完成，以下步骤待真机环境可用后执行
> （待真机验证清单；2.15 线 r27 真机数据为参照基线）。

## 1. 编译

### 1.1 前置条件

- Mars HTHPCC 软件栈：HTHPCC SDK 3.10.2.6（`/opt/hpcc`，含 htcc 编译器、
  cu-bridge、hccl/hcdnn/hcblas/hcpti 等库）。
- Python 3.12（cp312；conda 3.12.11 + venv 隔离）。
- 宿主工具链：gcc/g++ 11.4 + make 4.3（Ubuntu 22.04 基线；离线机用
  build-essential 依赖闭包安装）。
- 构建依赖：47 个 cp312 wheel 离线 wheelhouse（见 DEPS.md 与
  `scripts/install_deps.sh`）。
- 磁盘 ≥ 40 GB；内存每编译 job 约 2 GB。

### 1.2 代码准备

```bash
git submodule sync
git submodule update --init --recursive
```

> 离线环境提示：若个别子模块目录为空（仅 gitlink 占位，如 psimd 类小型
> 子模块），需以完整对象库离线填充（无法联网克隆），否则 CMake 配置阶段
> 报子模块不完整。排查口径：`git submodule status` 全量核对，勿只抽查大子模块。

### 1.3 环境变量（构建与运行共用）

```bash
export HPCC_PATH=/opt/hpcc
export PATH=$HPCC_PATH/htgpu_llvm/bin:$HPCC_PATH/tools/cu-bridge/tools:$HPCC_PATH/bin:$PATH
# htcc 位于 htgpu_llvm/bin（不在 bin/，后者为 hpccinfo/hcclras/ht-report 等运行时工具）
export LD_LIBRARY_PATH=$HPCC_PATH/lib:$HPCC_PATH/htgpu_llvm/lib:$HPCC_PATH/ompi/lib:$LD_LIBRARY_PATH
# 宿主 g++ 编译的 TU 需要 SDK 头文件全子目录（htcc 有内置路径兜底，g++ 没有）；
# 排除 thrust/hctlass（thrust/limits.h 会遮蔽系统 limits.h 引发级联错误）
export CPLUS_INCLUDE_PATH=$HPCC_PATH/include:$(ls -d $HPCC_PATH/include/*/ | grep -vE '/(thrust|hctlass)/$' | tr '\n' ':' | sed 's/:$//')
export C_INCLUDE_PATH=$CPLUS_INCLUDE_PATH
export CUCC_CMAKE_ENTRY=2 CUCC_USE_GOPENMP=1 CUCC_TARGETS=htcore1000
export TORCH_CUDA_ARCH_LIST=8.0 BUILD_TEST=0 USE_NINJA=0 MAX_JOBS=$(nproc)
export USE_DISTRIBUTED=1 USE_SYSTEM_NCCL=1 USE_GLOO=1 USE_MPI=0
# 每次构建使用独立 cu-bridge farm，避免并行构建竞态：
export CUBRIDGE_HOME=<独立目录>
```

### 1.4 构建依赖安装（离线）

```bash
python -m pip install --no-index --find-links <wheelhouse目录> -r mars/DEPS.md  # 或按 DEPS.md 清单逐项
bash mars/scripts/install_deps.sh <wheelhouse目录>
```

### 1.5 构建

```bash
# 方式一（推荐，含产物门禁：日志级 Error 检测 + wheel 内容校验）：
bash mars/scripts/build.sh 2.16 <jobs> direct
# 方式二（直接）：
python setup.py bdist_wheel
```

产物：`dist/torch-2.16.0+torch2.16.0.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl`
（文件名归一化形态；体积待真机构建后回填，2.15 线参考约 281 MB）。

### 1.6 构建门禁（防假 PASS 三件）

cu-bridge `cmake_hpcc` 会吞掉 make 的退出码（BUILD_RC 假 0 真实发生过），
构建成功判定必须同时满足：

1. 构建日志无 `\] Error [0-9]+`（`mars/scripts/build.sh` 已内置检测）；
2. wheel 内 `torch/_C*.so` 存在（2.15 的 `_C` install 规则已补非 SKBUILD 分支，
   否则 setuptools 路径 wheel 缺 `_C.so`、import torch 必败）；
3. `nm -D` 抽检：hc*（hccl/hcdnn/hcblas/hcpti 等）符号在位（352 个）、
   mc* 符号 0、`ldd` 缺失依赖 0、libtorch_cuda 实链 hccl。

### 1.7 增量构建与重配置

- 仅改动文件重编；改动 CMakeLists.txt 触发重配置。
- 切换 cmake 开关（如 USE_DISTRIBUTED）后 CMakeCache 残留旧值不会自动
  reconfigure：需清理/修改缓存并 touch CMakeLists.txt 强制重配置。

## 2. 验证

### 2.1 安装与冒烟

```bash
pip install --no-index --no-deps dist/torch-2.16.0+torch2.16.0.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available(), torch.cuda.device_count()); print(torch.ones(2).cuda())"
# 期望：2.16.0+torch2.16.0-hpcc3.10.2.6（安装后版本保留原始连字符形态）/ True 2 / tensor([1., 1.], device='cuda:0')
```

> `HPCC_PATH` 是部署契约：未设置则走 CPU 回退路径（USE_HPCC=False），
> 不得当作 GPU 验证通过。

### 2.2 功能测试（单卡）

```bash
python mars/tests/functional_test.py 2.16.0
# 期望：27/27（版本/CUDA 元数据、torch.where 位精确、13 算子精度项 fp32/fp16、
# 训练循环、checkpoint 位精确往返、autocast）
```

### 2.3 分布式测试（hccl 双卡）

```bash
torchrun --nproc_per_node=2 mars/tests/dist_test.py
# 期望：5/5（hccl init、all_reduce sum/mean 位精确、all_gather、broadcast、双卡训练参数同步）
```

### 2.4 CA-1 冒烟（special 函数 dtype 面）

```bash
python mars/tests/ca1-smoke-2.16.py
# 期望：14/14（i0/i0e 全 dtype；i1/i1e float/double 正常，CUDA Half/BFloat16
# 干净报错 not implemented——上游潜在缺陷 ACL-12239 处置，schema 保持）
```

### 2.5 运行注意

- 共享 GPU 机器上可能出现驱动 `htccCreateQueueBlock ioctl timeout` 重试——
  属 GPU 争用（非构建缺陷），驱动重试后自愈。
- 测试判读以 GPU vs CPU 参考对照为准；不得以上游 docstring 期望为断言。
- 逐项清单与四态追踪见 [reports/](reports/)；已知问题见 [docs/KNOWN-ISSUES.md](docs/KNOWN-ISSUES.md)。

## 3. 运行（Demo）

```bash
# libtorch C++ API 示例（cmake_hpcc/make_hpcc 编译 + 运行）：
bash mars/samples/libtorch_demo/run_libtorch_demo.sh
# CUDA extension 示例（setuptools 打包 + JIT compile）：
bash mars/samples/cpp_extension_cuda_demo/run_cpp_extension_cuda_demo.sh
```

案例说明与预期输出见 [samples/README.md](samples/README.md)。
