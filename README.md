# PyTorch 2.15.0 for Mars HTHPCC

PyTorch 2.15.0 的 Mars HTHPCC 支持版本：面向 **Mars X201 GPU / HPCC 3.10.2.6 / Python 3.12（cp312）/ Linux x86_64** 从源码构建。

- 产物：`torch-2.15.0+mars3.10.2.6-cp312-cp312-linux_x86_64.whl`
- 分支 / tag：`2.15` / `2.15.0-mars3.10.2.6`
- 验证：功能 27/27、分布式 5/5（传统 ProcessGroupNCCL + hccl 双卡）、CA-1 冒烟 14/14（Mars X201 真机）

## 1 源码说明

- **基线**：官方 PyTorch `v2.15.0`（commit `31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457`），分支首两个提交为 `init empty branch` + `baseline(pytorch 2.15.0)`，便于与适配 diff 分离追溯。
- **适配层**：MetaX 2.13 适配树三方合并注入（base=官方 v2.13.0 / ours=官方 v2.15.0 / theirs=MetaX 2.13；691 新增、294 修改、68 冲突全部人工解决）+ hpcc 命名空间替换（maca/MetaX/mc/mx → hpcc/Mars/hc/ht）。
- **构建入口**：上游 2.15 迁移至 PEP 517 / scikit-build-core；本移植恢复 2.13 时代 `setup.py` + `tools/setup_helpers/{cmake,cmake_utils,env}.py` + `tools/build_pytorch_libs.py` 链，对接 cu-bridge `cmake_hpcc`（nvcc→cucc→htcc 转译，CUDA 11.6 接口呈现）。
- **子模块**：保持上游 v2.15.0 pin（gitlink，物化内容不随分支提交）；kineto/concurrentqueue/gemmlowp/miniz/valgrind 在 2.15 上游已内联，kineto 嵌套 googletest/fmt/dynolog 物化内容入库。
- **关键适配点**：`USE_HPCC` 编译门控贯穿算子/分布式/构建（hcpti 无 CUPTI 全套、hccl 无 NCCL 2.27+ config 字段与设备侧信号原语、htcc 拒绝部分 NVIDIA PTX/asm）；`torch/CMakeLists.txt` 增加非 SKBUILD 的 `_C.so` install 规则（setuptools 路径必需，否则 wheel 缺 `torch/_C*.so`）。

## 2 构建（前置条件与环境）

**前置条件**

- Mars 软件栈：HPCC SDK（如 `/opt/hpcc`，含 htcc 编译器、cu-bridge、hccl/hcdnn/hcblas/hcpti 等库），3.10.2.6 验证。
- Python 3.12 及构建依赖：pyyaml、numpy、sympy、networkx、jinja2、filelock、typing-extensions 等（cmake/ninja 可选）。
- 每次构建使用独立 cu-bridge farm，避免并行构建竞态：`export CUBRIDGE_HOME=<独立目录>`。

**环境变量**

```shell
export HPCC_PATH=/opt/hpcc
export PATH=$HPCC_PATH/htgpu_llvm/bin:$HPCC_PATH/tools/cu-bridge/tools:$HPCC_PATH/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/lib:$HPCC_PATH/htgpu_llvm/lib:$HPCC_PATH/ompi/lib:$LD_LIBRARY_PATH
# 宿主 g++ 编译的 TU 需要 SDK 头文件全子目录（htcc 有内置路径兜底，g++ 没有）；
# 排除 thrust/hctlass（thrust/limits.h 会遮蔽系统 limits.h 引发级联错误）
export CPLUS_INCLUDE_PATH=$HPCC_PATH/include:$(ls -d $HPCC_PATH/include/*/ | grep -vE '/(thrust|hctlass)/$' | tr '\n' ':' | sed 's/:$//')
export C_INCLUDE_PATH=$CPLUS_INCLUDE_PATH
export CUCC_CMAKE_ENTRY=2 CUCC_USE_GOPENMP=1 CUCC_TARGETS=htcore1000
export TORCH_CUDA_ARCH_LIST=8.0 BUILD_TEST=0 USE_NINJA=0 MAX_JOBS=<核数>
export USE_DISTRIBUTED=1 USE_SYSTEM_NCCL=1 USE_GLOO=1 USE_MPI=0   # 分布式（传统后端）
```

## 3 编译

```shell
cd <源码树>
# 方式一（推荐，含产物门禁）：
bash <mars-build>/scripts/build_old_ver.sh 2.15 <jobs> direct
# 方式二（直接）：
python setup.py bdist_wheel
```

- 产物：`dist/torch-2.15.0+mars3.10.2.6-cp312-cp312-linux_x86_64.whl`（约 281 MB）。
- **构建门禁注意**：cu-bridge `cmake_hpcc` 会吞掉 make 的退出码（BUILD_RC 假 0）——校验请以日志中 `\] Error [0-9]+` 与 wheel 内容（`torch/_C*.so` 存在、`nm -D` hc* 符号在位）为准。
- 增量构建：仅改动文件重编；改动 CMakeLists.txt 会触发重配置。

**安装与冒烟**

```shell
pip install --no-index --no-deps dist/torch-2.15.0+mars3.10.2.6-cp312-cp312-linux_x86_64.whl
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available(), torch.cuda.device_count()); print(torch.ones(2).cuda())"
# 期望：2.15.0+mars3.10.2.6 / True 2 / tensor([1., 1.], device='cuda:0')
```

## 4 模型量化

| 特性 | 状态 | 说明 |
|---|---|---|
| fp16 / bf16 autocast | ✅ 实测 | `torch.autocast("cuda", dtype=torch.float16/bfloat16)`；算子矩阵 fp16 项真机通过 |
| int4mm（W4A16） | 🔧 已适配 | hctlass `hctlassGemmScale` WQUANT4 groupwise 路径（2.13 净新增益，超 MetaX 参照基线——参照包 int4mm 本身即缺口）；限制 `qGroupSize ≤ 128`；2.15 代码继承 |
| GroupMM（bf16 grouped mm） | ⚠️ fallback | fallback 路径数值正确（per-group 计算）；NVIDIA fast path 排除（cutlass 4.x red.gpu PTX 被 htcc 拒绝）、hctlass fast path 为 SDK 能力缺口（hctlassContiguousGroupedGemm 不支持 bf16×bf16） |
| RowwiseScaledMM / ScaledGroupMM（fp8×fp8） | ❌ 门控 | Mars 硬件不支持 fp8×fp8 GEMM（上游 sm90 专用路径），调用干净报错 |
| torch.ao 量化算子（quantized conv/linear 等） | 🔧 随基线 | v7 路径保留（cudnn v7 via cu-bridge）；量化算子矩阵未纳入 2.15 真机验证口径 |

> 量化相关缺口的根因与处置详见团队缺口清单（gaps-2.15.md §2）。fp8 计算（e4m3/e5m2 GEMM）为 Mars 硬件缺口，与 2.10/2.13 基线一致。

## 5 测试验证

真机验证套件（Mars X201 双卡，HPCC 3.10.2.6）：

| 套件 | 结果 | 覆盖 |
|---|---|---|
| functional_test.py 2.15.0 | **27/27** | 版本/ CUDA 元数据、torch.where P0 位精确（GPU vs CPU）、13 算子精度项（add/matmul/conv2d/softmax/layer_norm/reduce/cat/embedding/relu/silu × fp32/fp16）、训练循环（loss 下降/无 NaN）、checkpoint 位精确往返、autocast |
| dist_test.py（torchrun --nproc_per_node=2） | **5/5** | hccl 后端 init、all_reduce sum/mean 位精确、all_gather、broadcast、双卡训练参数同步 |
| CA-1 冒烟 | **14/14** | special.i0/i0e 全 dtype、i1/i1e float/double + CUDA Half/BFloat16 干净报错、GPU↔CPU 一致性 |
| 防假 PASS 核验 | ✅ | `nm -D` hc*（hccl/hcdnn/hcblas/hcpti 等）符号 352、mc* 符号 0、`ldd` 缺失依赖 0、libtorch_cuda 实链 hccl |

```shell
# 功能测试
python functional_test.py 2.15.0
# 分布式测试（hccl 双卡）
torchrun --nproc_per_node=2 dist_test.py
```

运行注意：共享 GPU 机器上可能出现驱动 `htkwCreateQueueBlock ioctl timeout` 重试——属 GPU 争用（非构建缺陷），驱动重试后自愈。

## 6 Release

- **版本**：`2.15.0+mars3.10.2.6`（PEP 440 local version）
- **wheel sha256**：`d907caa11e56f80813e9cd694255ad2846afd8f3400660f1ca9cceb5cbf9cc29`（294,834,695 B）
- **GitHub Release**：`mzyuan-metax/pytorch-mars` → tag `2.15.0-mars3.10.2.6`（附注 tag、不带 v）
- **分支**：`2.15`（init → baseline v2.15.0 → migrate+fix → ci 清理 → feat(distributed)）

## 7 已知缺口与限制

- **分布式子集**：传统 ProcessGroupNCCL 后端可用；torchcomms/nccl2 新后端（opt-in）、symm_mem NCCL 后端（hccl 缺 WaitSignal/PutSignal 信号原语）、symm_mem CUDA 后端（2.15 驱动 API 句柄流与 hcpti 不兼容）在 hpcc 下不可用——待 MetaX hccl 补齐后恢复。
- **jiterator 关闭**：hpcc 下 special 函数走传统 gpu_kernel 路径。
- **special.i1/i1e CUDA Half/BFloat16**：干净报错 `not implemented`（上游潜在缺陷 ACL-12239）；float/double 与 CPU 端全 dtype 正常，i0/i0e 全 dtype 正常。
- **sm90 级特性 N/A**：fp8×fp8 GEMM、AsyncMM、TMA/CUtensorMap 等不适用于 Mars X201（与 2.10/2.13 基线一致）。
- **torch.compile / AOTInductor**：支持面不完整（triton 生态包未随核心 wheel 分发）；eager 主路径不受影响。

> 完整缺口清单（含根因、处置、依赖与 hccl-mars 评估）见团队文档 `gaps-2.15.md`。
