# PROMPT — pytorch-mars 安装验证完整提示词

> 根目录 README「提示词」节的完整版与约束。本文件为结构化文档（非技能）。
> 使用方式：将下方提示词交给 AI agent 执行；agent 应逐步报告结果、失败即止。
> 适用范围：本仓库各分支通用；main 分支（上游 main 基线）目标版本段为
> 2.17.0a0（版本段断言传 `2.17.0a0`，见 mars/tests/README.md）。

## 完整提示词

```text
在 Mars HTHPCC 真机环境安装并验证 pytorch-mars（PyTorch Mars 支持版本），
按序执行、每步报告结果、失败即止：

1. 检测运行环境：
   - GPU：ht-smi 确认识别 Mars GPU；/dev/htcd 设备节点存在且当前用户在 video 组；
   - SDK：echo $HPCC_PATH（如 /opt/hpcc）；$HPCC_PATH/htgpu_llvm/bin/htcc --version
     有输出（注意 htcc 在 htgpu_llvm/bin，不在 SDK bin/；见 mars/ENV.md）；
     ls $HPCC_PATH/lib/libhccl.so 在位；
   - cu-bridge：$HPCC_PATH/tools/cu-bridge/tools 在 PATH（nvcc/cucc 可调用）。

2. 下载源码：
   - git clone <本仓库> && git checkout <目标版本分支>；
   - git submodule sync && git submodule update --init --recursive；
   - 离线环境：子模块若为 gitlink 占位（目录为空），需以完整对象库离线填充，
     否则 CMake 配置报子模块不完整。

3. 编译（按 mars/QUICK_START.md §1）：
   - 设置环境变量（HPCC_PATH/PATH/LD_LIBRARY_PATH/CPLUS_INCLUDE_PATH（SDK 头全子目录，
     排除 thrust|hctlass）/CUCC_CMAKE_ENTRY=2/CUCC_TARGETS=htcore1000/
     TORCH_CUDA_ARCH_LIST=8.0/USE_DISTRIBUTED=1/CUBRIDGE_HOME=<独立目录>）；
   - 离线安装构建依赖：pip install --no-index --find-links <wheelhouse>（见 mars/DEPS.md）；
   - bash mars/scripts/build.sh <版本> <jobs> direct（含产物门禁）或 python setup.py bdist_wheel；
   - 产物门禁（防假 PASS）：日志无 "] Error N"；wheel 内 torch/_C*.so 存在；
     nm -D 抽检 hc* 符号在位、mc* 为 0；ldd 无缺失依赖。

4. 安装：
   - pip install --no-index --no-deps dist/<wheel 文件名>（构建 venv 与测试 venv 分离）。

5. 运行验证（按 mars/QUICK_START.md §2）：
   - 冒烟：python -c "import torch; print(torch.__version__); print(torch.ones(2).cuda())"
     期望版本段与 mars/AGENTS 口径一致、输出 cuda:0 张量；
   - 功能：python mars/tests/functional_test.py <版本>（期望全过）；
   - 分布式（双卡）：torchrun --nproc_per_node=2 mars/tests/dist_test.py（期望全过）；
   - Demo：bash mars/samples/libtorch_demo/run_libtorch_demo.sh（期望 passed）。
```

## 约束（agent 必须遵守）

1. **每步报告结果**：命令、退出码、关键输出摘录；失败即止，不得跳步或静默继续。
2. **HPCC_PATH 部署契约**：未设置 HPCC_PATH 时 torch 走 CPU 回退
   （USE_HPCC=False）——此时的"通过"不得当作 GPU 验证；先检查再跑。
3. **设备命名空间**：一律使用 `torch.cuda` / `.cuda()` / `device="cuda"`（CUDA
   兼容语义，标准 PyTorch API）；不存在 torch.hpcc/torch.mars 设备模块。
4. **判据**：数值正确性以 GPU vs CPU 参考对照为准；不得以上游 docstring 期望
   为断言（存在双伪失败风险）。
5. **已知限制不 surprise**：fp8×fp8 GEMM、AsyncMM、torchcomms/nccl2 新后端等
   在 hpcc 下门控/干净报错（见 AGENTS.md §7 与 mars/reports/），属预期行为。
6. **驱动重试现象**：共享 GPU 争用时 `htccCreateQueueBlock ioctl timeout`
   驱动重试后自愈——记录现象后继续，不判失败。
7. **安全**：不修改源码树适配层（USE_HPCC 门控等）；遇到构建/运行异常先对照
   mars/docs/KNOWN-ISSUES.md 与 AGENTS.md §5，仍无法解决时报告而不是自行绕过。
