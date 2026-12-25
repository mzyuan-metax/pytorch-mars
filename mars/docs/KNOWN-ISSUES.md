# KNOWN-ISSUES — 已知问题与规避

> 集中记录「现象 → 根因 → 规避 → 影响版本 → 是否上游缺陷 → 状态」。
> 与能力缺口（reports/ 不支持清单）分开：本文件偏问题/坑/行为差异，缺口清单偏能力面。
> 状态：待深挖 / 已规避 / 已修复 / 已转支持。

## A. 功能面（运行时行为）

1. **fp8×fp8 GEMM 不可用**（RowwiseScaledMM / ScaledGroupMM，`_scaled_mm` fp8 路径）
   → 根因：Mars 硬件不支持 fp8×fp8 GEMM（上游 sm90 专用路径）→ 规避：`!USE_HPCC`
   门控，运行时干净报错（TORCH_CHECK 明确消息）→ 影响版本：2.10/2.13/2.14/2.15 →
   非上游缺陷（平台差异）→ 已规避（文档化缺口，硬件限制类）。
2. **GroupMM bf16 fast path 缺失**（bf16 grouped mm）→ 根因：cutlass 4.x
   collective API 的 red.gpu "l" PTX 被 htcc 拒绝；hctlass fast path 为 SDK 能力
   缺口（hctlassContiguousGroupedGemm 不支持 bf16×bf16）→ 规避：fallback 路径
   （per-group 计算）数值正确、性能较低；SDK 缺口已向 SDK 方提需求 → 影响版本：
   2.6+ → 上游/SDK → 已规避（SDK 能力缺口类）。
3. **AsyncMM 排除**（async_input_mm 等对称内存异步算子）→ 根因：深绑 sm90 TMA
   warp-specialized cooperative gemm + sm90 kernel scheduler（chunk_signals）；
   目标架构 sm80 档无法承载；通信侧 hccl 缺 NCCL 风格细粒度 chunk-signal/wait
   原语 → 规避：USE_HPCC 排除 + stub 保注册（schema 保持）→ 影响版本：2.13/2.14/2.15 →
   架构限制 → 已文档化（2026-12-17 决策：接受缺口，不做移植/重写尝试）。
4. **torchcomms/nccl2 新后端、symm_mem NCCL/CUDA 后端不可用**（2.15 新增子集）
   → 根因：hcclConfig_v21400 缺 2.27+ 字段（commName/collnetEnable/CTAPolicy 等）、
   hccl 缺 WaitSignal/PutSignal 设备侧信号原语与弹性 API（CommGrow/CommSuspend/
   CommRevoke）；symm_mem CUDA 后端 2.15 驱动 API 句柄流（cuMemExport/
   ImportFromShareableHandle）hcpti 不提供 → 规避：nccl2 分支 `!USE_HPCC` 编译
   排除；symm_mem NCCL stub（nccl_dev_cap.hpp 门控）；make_peer_alloc_info
   TORCH_CHECK 干净降级 → 影响版本：2.15（2.14 的 nccl2 缺口更宽，见 A.10）→
   SDK 能力缺口 → 待 hccl 补齐。
   传统 ProcessGroupNCCL 后端**可用**（dist_test 5/5）。
5. **special.i1 / i1e CUDA Half/BFloat16 干净报错**（`not implemented`）→ 根因：
   上游潜在缺陷 ACL-12239（chebyshev 系数仅 float/double）+ jiterator 在 hpcc 下
   关闭 → 规避：干净报错（schema 保持）；float/double 与 CPU 端全 dtype 正常、
   i0/i0e 全 dtype 正常 → 影响版本：2.6+ → 上游潜在缺陷 → 已文档化（CA-1 冒烟
   14/14 含此项断言）。
6. **jiterator（NVRTC JIT）关闭** → 根因：hpcc 下 `AT_USE_JITERATOR()=false` →
   影响：special 函数走传统 gpu_kernel 路径（功能正常）→ 影响版本：2.6+ →
   平台差异 → 已文档化。
7. **torch.compile / AOTInductor 支持面不完整** → 根因：triton 生态包未随核心
   wheel 分发 → 规避：eager 训练/推理主路径不受影响；inductor/flex 性能为负
   默认不启用 → 影响版本：全版本 → 生态 → 已文档化。
8. **2.0 MHA-BLAS flashattention 后端不可用**（`_scaled_dot_product_mha_blas_cuda`）
   → 根因：依赖的 flashattention 符号由旧版 hcblas 库提供，HTHPCC 3.10.2.6 的
   libhcblas 未导出（nm 实证=0）→ 规避：算子注册与 schema 保持，运行时干净报错；
   请使用 `torch.nn.functional.scaled_dot_product_attention` 或 math/mem-efficient
   路径 → 影响版本：2.0 → SDK → 已文档化（缺口）。
9. **2.0 已知失败清单**（历史口径）：cuFFT（complex32/64 部分用例）、jiterator
   非连续样本、linalg cholesky backward、ctc_loss（ACL-11417，上游 Jira）、
   tf32 conv、bessel j1 float64（32-bit 寻址）等 → 明细见 ../reports/legacy/
   （2.0 时代 runtest 失败清单）→ 影响版本：2.0 → 混合（工具链/hcblas/上游）→
   已文档化（历史记录；2.4+ 口径未复现同面失败）。
10. **nccl2 新后端 hccl 版本缺口**（2.14 新增，比 A.4 的 2.15 子集更宽）→
    根因：2.14 上游分布式重构出 nccl2 新后端（`c10d/nccl2/`），引用 NCCL
    2.27+/2.28+/2.29+ API 与 config 字段（ncclCommRevoke/GetUniqueId/Grow/
    Suspend/Resume/MemStats/WindowRegister/PutSignal/Signal/AlltoAll、commName、
    nChannelsPerNetPeer、nvlinkCentricSched、NCCL_CONFIG_UNDEF_INT、ncclMaxRedOp），
    hccl 版本码虚高但缺这些 API/字段（hcclConfig_v21400 仅 11 字段）→ 规避：
    全部 `!defined(USE_HPCC)` 门控或映射 hccl 对应物（HCCL_CONFIG_UNDEF_INT /
    hcclMaxRedOp）；传统 ProcessGroupNCCL 后端**可用**（dist_test 5/5）→
    影响版本：2.14 → SDK 能力缺口 → 待 hccl 补齐。
11. **TMA 描述符路径不可用**（inductor static_launcher case 'M'，2.14 新增门控）
    → 根因：`static_launcher/cuda.cpp` TMA 描述符路径引用 CUtensorMap（CUDA 12+/
    sm90 TMA 驱动类型），CUDA 11.6 兼容运行时无 → 规避：`!defined(USE_HPCC)`
    门控 + case 'M' 调用点干净报错（移植 main 同款门控）→ 影响版本：2.14 →
    架构限制（TMA/sm90 不匹配）→ 已文档化（与 A.3 AsyncMM 同族决策）。

## B. 构建面（实机踩坑与规避）

1. **cu-bridge cmake_hpcc 吞 make 退出码**（BUILD_RC 假 0，wheel 打包旧库）
   → 规避：门禁三件——RC + 日志级 `\] Error [0-9]+` 检测（build.sh 内置）+ 关键
   .so mtime/内容抽检 → 影响版本：全版本构建 → 工具链 → 已规避（r22 教训）。
2. **2.15 wheel 缺 `torch/_C*.so`**（import torch 必败）→ 根因：上游 `install
   (TARGETS _C)` 仅 `if(SKBUILD)` 生效，setuptools 路径不安装 → 规避：
   torch/CMakeLists.txt 增加非 SKBUILD `else()` install 规则（DESTINATION "."）
   → 影响版本：2.15 → 上游构建系统陷阱 → 已修复（r19→r20）。
3. **gitlink-only 子模块**（psimd 类小型子模块离线包为占位）→ CMake 配置报子模块
   不完整 → 规避：从本地完整对象库重传已填充子模块；`git submodule status` 全量
   核对（勿只抽查大子模块）→ 影响版本：离线构建 → 离线打包 → 已规避。
4. **CMakeCache 残留**：切 cmake 开关（USE_DISTRIBUTED 等）后旧值不自动
   reconfigure → 规避：sed 缓存 + touch CMakeLists.txt 强制重配置 → 已规避。
5. **htcc 静默失败开关**（`-htgpu-hoist-else-arrive` 类：静默 exit 0 不产 .o，
   链接期才暴露）→ 规避：可疑开关逐 TU 隔离验证；2.8 Shape.cu 源码级关闭 →
   影响版本：2.8 构建 → 工具链 → 已修复。
6. **SDK 头文件子目录**：宿主 g++ TU 需 `$HPCC_PATH/include` 全子目录（htcc 有
   内置兜底、g++ 没有）；排除 thrust/hctlass（thrust/limits.h 遮蔽系统 limits.h
   级联错误）→ 已规避（CPLUS_INCLUDE_PATH 口径固化，见 ../ENV.md §4）。
7. **htcc 位置**：`$HPCC_PATH/htgpu_llvm/bin/htcc`（不在 `bin/`，后者为运行时
   工具）；`which htcc` 失败 ≠ SDK 缺件 → 已规避（PATH 口径固化）。
8. **NCCL 版本头与 config 结构不一致**：HCCL_VERSION_CODE=23004（`torch.cuda
   .nccl.version()` 报 (2,30,4)）但 hcclConfig 仍 v21400 → config 字段访问必须
   USE_HPCC 门控（NcclApi 2.27/2.28 分支）→ 影响版本：2.15 分布式 → SDK →
   已规避。
9. **htcc 拒绝部分 NVIDIA PTX/asm**（cutlass 4.x red.gpu、ChunkCat "l" asm、
   TMA static_launcher、CUDASymmetricMemoryTypes、Conv_v7 语法）→ USE_HPCC 门控/
   fallback 逐项处置（见 A.2/A.3 与源码门控点）→ 已规避。
10. **kineto 世代 / pin 对齐**（2.14 新增）：2.14 上游把 kineto 改回 gitlink
    子模块（pin `15f4784a`，pytorch/kineto）；随仓 kineto 的元数据字段目录
    （MetadataFieldCatalog.h 静态头）与 CUPTI 12.x 世代较新，SDK hcpti 为
    CUPTI ~11.6 世代 → 规避：USE_HPCC 传入 kineto 编译定义（libkineto
    CMakeLists KINETO_DEFINITIONS 传播）+ CuptiActivity.h /
    CuptiActivityProfiler.cpp 字段级降级（HPCC_SYNC_CUDA_EVENT_ID 宏占位
    cudaEventId、HCPTI_SYNCHRONIZATION_INVALID_VALUE 哨兵、OCC_LIMIT_BARRIERS/
    blockLimitBarriers 门控）；嵌套依赖 fmt/googletest/json/dynolog 需按 pin
    物化（tarball 不含 gitlink 内容）→ 影响版本：2.14 构建 → 世代对齐 →
    已修复（真机构建闭环）。
11. **GRAPH_TRACE 活动类型缺失**（2.14 新增）：pin 版 kineto 的 ActivityType
    无 GRAPH_TRACE（2.13 适配曾引用）→ 规避：kineto_shim.cpp 移除该引用 →
    影响版本：2.14 构建 → 世代差异 → 已修复。
12. **c10::array_of 缺失**（2.14 新增）：2.14 的 c10 无 array_of（2.15+ 工具）
    → 规避：sdp_utils.cpp 的 hpcc flash attention dtype 表改用 std::array →
    影响版本：2.14 构建 → 上游世代差异 → 已修复。
13. **DynamicCast / DispatchKeyExtractor 合并伪影**（2.14 新增）：上游 2.14 把
    fetch_and_cast case 宏改非限定 → hpcc 路径需专用限定宏
    FETCH_AND_CAST_CASE_HPCC / CAST_AND_STORE_CASE_HPCC（含 without-assert
    变体）；三方合并 hunk 边界曾丢 DispatchKeyExtractor 一个闭合括号 →
    规避：限定宏 + 括号修复 → 影响版本：2.14 构建 → 合并伪影 → 已修复。

## C. 流程面（命名替换与评审）

1. **子串替换误伤**：`mxn`（FBGEMM 矩阵术语，非厂商命名）、multicast `mc_`
   前缀（mc_addr_ 更名误伤）、`MX_SCALE`/`mxfp4` 类浮点术语 → 规避：保护清单 +
   长串优先 + verify 残留扫描 + 自然词专项抽查；transpose_mxn→transpose_htn 误伤
   已回退（mxn 保护入规则）→ 已规避。
2. **launcher 分派语义**：gpu_kernel_opaque（位级选择）误换 dynamic-cast 产生
   fp32→uint32 值转换损坏（where P0）→ 分派语义核对入评审清单 + 算子矩阵兜底 →
   已修复（2.13）。

## D. 运行时现象（非缺陷）

1. **驱动 `htccCreateQueueBlock ioctl timeout` 重试**：共享 GPU 争用（其他服务/
   并行构建）下偶发，驱动重试后自愈 → 记录现象继续，不判失败 → 已知现象。
2. **`HPCC_PATH` 未设置**：torch 走 CPU 回退（USE_HPCC=False）——部署契约，
   未设置时的"通过"不得当作 GPU 验证 → 已知契约。
