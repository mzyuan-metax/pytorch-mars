# PyTorch 2.15.0 for Mars HTHPCC

PyTorch 2.15.0 的 Mars HTHPCC 支持版本：面向 **Mars X201 GPU / HPCC 3.10.2.6 / Python 3.12（cp312）/ Linux x86_64** 从源码构建。基线为官方 PyTorch v2.15.0，注入 Mars 适配层（命名空间迁移 + hpcc 工具链适配）。

产物：`torch-2.15.0+mars3.10.2.6-cp312-cp312-linux_x86_64.whl`

## 编译过程

### 前置条件

- Mars 软件栈已安装：HPCC SDK（如 `/opt/hpcc`，含 htcc 编译器、cu-bridge、hccl/hcdnn/hcblas 等库）
- Python 3.12 及构建依赖（pyyaml、numpy、sympy、networkx、jinja2、filelock、typing-extensions 等；cmake/ninja 可选）
- 每次构建使用独立 cu-bridge farm，避免并行构建竞态：`export CUBRIDGE_HOME=<独立目录>`

### 环境变量

```shell
export HPCC_PATH=/opt/hpcc
export PATH=$HPCC_PATH/htgpu_llvm/bin:$HPCC_PATH/tools/cu-bridge/tools:$HPCC_PATH/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/lib:$HPCC_PATH/htgpu_llvm/lib:$HPCC_PATH/ompi/lib:$LD_LIBRARY_PATH
# 宿主 g++ 编译的 TU 需要 SDK 头文件全子目录（htcc 有内置路径兜底，g++ 没有）
export CPLUS_INCLUDE_PATH=$HPCC_PATH/include:$(ls -d $HPCC_PATH/include/*/ | grep -vE '/(thrust|hctlass)/$' | tr '\n' ':' | sed 's/:$//')
export C_INCLUDE_PATH=$CPLUS_INCLUDE_PATH
export CUCC_CMAKE_ENTRY=2 CUCC_USE_GOPENMP=1 CUCC_TARGETS=htcore1000
export TORCH_CUDA_ARCH_LIST=8.0 BUILD_TEST=0 USE_NINJA=0 MAX_JOBS=<核数>
```

### 构建

```shell
cd <源码树>
bash hpcc_tools/build_and_run.sh --hpcc_path /opt/hpcc --py_setup_cmd bdist_wheel --max_jobs 64
# 或直接：python setup.py bdist_wheel
```

构建成功后 wheel 位于 `dist/`。安装与验证：

```shell
pip install --no-index --no-deps dist/torch-2.15.0+mars3.10.2.6-cp312-cp312-linux_x86_64.whl
python -c "import torch; print(torch.__version__); print(torch.ones(2).cuda())"
```

## 支持项

- `torch.cuda` API 命名空间（CUDA 兼容语义；cu-bridge 呈现 CUDA 11.6 接口、cudnn 8.4）
- 基础训练/推理：matmul、conv2d、softmax、layer_norm 等常用算子（fp32/fp16/bf16）、autocast、checkpoint 保存/加载
- 设备管理、流/事件等运行时特性（hc_runtime）

## 不支持项

- **分布式支持情况**：传统 ProcessGroupNCCL 后端**可用**（hccl，真机实测 5/5：all_reduce sum/mean、all_gather、broadcast、双卡训练参数同步；`torch.distributed.init_process_group(backend="nccl")` 正常）。hpcc 下不可用的子集：torchcomms/nccl2 新后端（opt-in `TORCH_DISTRIBUTED_USE_TORCHCOMMS`，依赖 NCCL 2.28+ 设备侧 API 与 hcclConfig 2.27+ 字段）、symm_mem NCCL 后端（hccl 缺 WaitSignal/PutSignal 信号原语，nccl_dev_cap.hpp 门控为 stub）、symm_mem CUDA 后端（2.15 驱动 API 句柄流与 hcpti 不兼容，干净报错降级）——待 MetaX hccl 补齐后恢复（2.0/2.4/2.6/2.8/2.10/2.13 版本的 hccl 分布式不受影响）
- jiterator（NVRTC JIT 编译）在 hpcc 下关闭（`AT_USE_JITERATOR()=false`，自动走非 JIT 路径）
- `torch.special.i1` / `torch.special.i1e` 的 Half/BFloat16 输入（干净报错；float/double 正常，`i0`/`i0e` 全 dtype 正常）
- sm90 级特性（fp8×fp8 GEMM、AsyncMM 等）不适用于 Mars X201（与 2.10/2.13 基线一致）
