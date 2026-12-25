# PORT-HISTORY — 版本移植记录

> 表格化逐版本记录（mars-hpcc-github §6A.11）。SDK 版本与 mars 版本标识仅
> 在本文件与 AGENTS.md 承载（README 禁 SDK 版本号）。

## 版本移植记录

| 日期 | 上游版本/基线 | SDK 版本 | 适配改动 | 性能优化项 | 真卡验证结论 | 对应分支/tag |
|---|---|---|---|---|---|---|
| 2026-12-17 | v2.0.0（适配基线树导入，非纯官方 tag） | 3.10.2.6 | 命名空间迁移 + 驱动命名残留修复 + 工具链适配（cuda.cmake USE_HPCC 门控、移除 htcc 不识别 `-mllvm -htgpu-*`、`__builtin_htc_*`/thrust::hc/kineto hcpti、cpp_extension SDK 头目录、mha_blas 头宏 HCBLASAPIENTRY）+ torch_cpu 驱动链接条件化（2.0 cmake 无 CUDA::cuda_driver target，回退直接路径链接 cu-bridge libcuda） | — | 全量编译通过；功能测试 test_cuda_hpcc 141 项通过；已知失败清单（cuFFT/jiterator/linalg backward/ctc_loss/tf32 conv/bessel 32bit，见 ../reports/legacy/）；**cp310**（上游版本边界：functorch/dynamo 绑定 CPython ≤3.11 ABI） | `2.0` / `2.0.0-mars3.10.2.6` |
| 2026-12-17 | v2.4.0（适配基线树导入） | 3.10.2.6 | 命名空间迁移 + 工具链适配（cuda.cmake 头部版本检测 USE_HPCC 门控、移除 `-mllvm -htgpu-*`、`__builtin_htc_*`/thrust::hc/kineto hcpti、cpp_extension SDK 头目录 hcr/hckl/htsml/hctx、torch_cpu 链接 cu-bridge libcuda 解析 wcuda*） | — | 全量编译通过；功能 27/27 + 分布式 5/5 | `2.4` / `2.4.0-mars3.10.2.6` |
| 2026-12-16 | v2.13.0（官方 tag，commit 独立基线提交） | 3.10.2.6 | 命名空间迁移 + 工具链适配 + **where P0 修复**（gpu_kernel_opaque 分派语义恢复，dynamic-cast 误换致 fp32→uint32 值转换损坏）+ **int4mm hctlass 实做**（净新增益，见转支持记录）+ 4D H2D copy 布局语义修复 + P2×5 迁移遗留清理 | int4mm（能力净新增，见转支持记录） | G0–G4 全链门禁：算子精度 445 PASS / 0 FAIL；框架测试 152/152（P0/P1 100%）；int4mm 24/24；质量门禁三方签署、无否决项 | `2.13` / `2.13.0-mars3.10.2.6`、`2.13.1-mars3.10.2.6` |
| 2026-12-17 | v2.10.0（2.10.0-hpcc 基线树导入，SDK 3.8.0 时代基线、重适配 3.10.2.6） | 3.10.2.6 | 命名空间迁移 + 工具链适配（`__builtin_htc_*`/thrust::hc、`-mllvm` 移除、kineto hcpti）+ torch_cpu 链接 cu-bridge libcuda（解析 kineto wcuda* 引用，移植 2.13 fix） | — | 全量编译通过；功能 27/27 + 分布式 5/5 | `2.10` / `2.10.0-mars3.10.2.6` |
| 2026-12-18 | v2.8.0（2.8.0-hpcc 基线树导入，SDK 3.8.0 时代基线、重适配 3.10.2.6） | 3.10.2.6 | 命名空间迁移 + 工具链适配（`__builtin_htc_*`/thrust::hc 命名统一、`-mllvm` 移除、**Shape.cu 静默失败开关源码级关闭**、kineto hcpti、cpp_extension SDK 头目录、torch_cpu cu-bridge libcuda、nccl/ProcessGroupNCCL hccl*Ext 接口、NCCLUtils 能力门控、fmt `_BitInt` 关闭） | — | 全量编译通过；功能与分布式全绿（同 2.10 口径）；wheel sha256 `ef191d7c…aad0d5` | `2.8` / `2.8.0-mars3.10.2.6` |
| 2026-12-18 | v2.6.0（官方 tag + 前代 2.4 适配层三方合并） | 3.10.2.6 | 前代适配层三方合并注入官方基线 + 命名空间替换 + 工具链适配（CUDALoops 2.6 API 对齐、symm_mem/NCCL USE_HPCC 门控、Indexing 类型对齐、policies elems_per_thread、curand 常量更名、include 恢复等 13 文件） | — | 全量编译通过；功能 27/27 + 分布式 5/5；wheel sha256 `e087a6f4…a7ef` | `2.6` / `2.6.0-mars3.10.2.6` |
| 2026-12-19 | v2.15.0（官方 tag，commit `31a77fc9c0a`） | 3.10.2.6 | 2.13 适配层三方合并（base=官方 v2.13.0 / ours=官方 v2.15.0 / theirs=2.13 适配树；691 新增、294 修改、68 冲突全人工解决）+ 恢复 setup.py + tools/setup_helpers 构建链对接 cu-bridge cmake_hpcc（上游 2.15 迁移至 scikit-build-core）+ `_C.so` 非 SKBUILD install 规则（r19→r20）+ **分布式启用**（传统 ProcessGroupNCCL 后端 + hccl，r22–r27：NcclApi 2.27/2.28 分支门控、SDMA 注册一致性、symm_mem 干净降级）+ r1–r20 真机构建修复（kineto CUPTI→HCPTI、c10 DynamicCast、htcc 兼容等） | — | r27 wheel：功能 27/27 + 分布式 5/5（hccl 双卡）+ CA-1 14/14；防假 PASS（hc* 352 / mc* 0 / ldd 0）；wheel 281 MB sha256 `d907caa1…cc29` | `2.15` / `2.15.0-mars3.10.2.6` |
| 2026-12-25 | v2.14.0（官方 tag，基线提交 `da3d98745c4`；version.txt=2.14.0a0 为上游约定） | 3.10.2.6 | 2.13 适配层三方合并（theirs=2.13 适配树；44 冲突全人工解决）+ 构建链恢复对齐 + 2.14 线构建修复：kineto 改回 gitlink 子模块（pin `15f4784a`）世代对齐（KINETO_DEFINITIONS 传播 + CuptiActivity 字段级降级 + 嵌套依赖 fmt/googletest/json/dynolog 按 pin 物化）、nccl2 新后端 hccl 版本缺口（2.27+/2.28+/2.29+ API 与 config 字段 `!defined(USE_HPCC)` 门控或映射 hccl 对应物）、GRAPH_TRACE 引用移除、c10::array_of→std::array、CUtensorMap/TMA 描述符 case 'M' 门控、DynamicCast 限定宏与 DispatchKeyExtractor 括号修复（见 2.14 分支 KNOWN-ISSUES A.10/A.11、B.10–B.13） | — | 远程真卡（2026-12-25，Mars GPU 双卡）：功能 27/27 + 分布式 5/5（hccl torchrun 双卡）+ CA-1 冒烟 14/14；CA-1 wheel 自检全过；wheel 329,830,077 B sha256 `d753f015…c6f` | `2.14` / `2.14.0-mars3.10.2.6` |
| 2026-12-24 | 上游 main 2.17.0a0（commit `71957e488ba`；基线提交 `203abb5471a`） | 3.10.2.6 | 2.15 适配层三方合并（base=官方 v2.15.0 / ours=官方 main / theirs=2.15 适配树）+ **nccl2 新后端结构门控**（hcclConfig_v21400 缺 2.27+ 字段：commName 等 → `!USE_HPCC` 门控 ProcessGroupNCCL/Lazy/Shrink/Backend）+ **layer_norm/group_norm hpcc opt 路径 param_t≠T 编译期门控**（上游 2.17 新增 param_t 模板参数；hpcc opt kernel 以 T 取 gamma/beta → `if constexpr` 门控，param_t≠T 走标准 kernel，功能不受影响）+ **kineto MetadataFieldCatalog 世代对齐**（USE_HPCC 传入 kineto 编译定义；hcpti 缺 CUPTI-12.x 字段级降级：cudaEventId 占位、OCC_LIMIT_BARRIERS 排除、hcpti 哨兵替换）+ SDMA impl 扩展至五设备键（Ops.cpp）+ htcc asm fallback 与 ubsan 宏/warp shuffle 恢复 + **wheel 版本标识对齐 mars 规范**（tools/generate_torch_version.py：`+torch<ver>-hpcc<SDK>` 连字符式，PEP 427/440 归一化点号式） | —（SDMA 快速路径未移植到 nccl2 新后端，性能面后续迭代项，见 KNOWN-ISSUES A.10） | 远程真卡（2026-12-24/25，Mars GPU 双卡）：功能 27/27 + 分布式 5/5（hccl torchrun 双卡）+ CA-1 冒烟 14/14（i1/i1e 干净报错 = ACL-12239 既有处置）；CA-1 wheel 自检全过（verify_wheel.py 参数化后）；wheel 346,532,310 B sha256 `1021a2f0…865d` | `main`（未发布） |

> 2.13 分支 version.txt 为 2.13.1（基线上传自官方 v2.13.0，后续按 2.13.1 口径
> 打 tag）；其余版本分支 version.txt 与上游 tag 一致；main 分支 version.txt =
> 2.17.0a0（与上游 main 一致，未发布）。

## 转支持记录（初判不支持 → 转支持）

| 项名 | 初判日期/版本 | 转支持日期/版本 | 根因 | 适配方案 | 验证结果 | 提交 |
|---|---|---|---|---|---|---|
| int4mm（W4A16，`_weight_int4pack_mm` / `_convert_weight_to_int4pack_mm`） | 2026-12-15 / 2.13（参照包 int4mm 本身即缺口：运行时报错 "not available for build" fallback） | 2026-12-16 / 2.13（G2） | 上游 NVIDIA 路径携 mma.sync PTX 被 htcc 拒绝；参照实现未交付可用 kernel | hctlass `hctlassGemmScale` WQUANT4 groupwise 实做（GEMM_W4A16_GROUPWISE_TN_16x64x128），nibble bias flip（XOR 0x88）编码桥接 + fp32 zero-point 修正项；ground truth = CPU 参考实现（int4mm_kernel.cpp，语义与上游一致） | 真卡 24/24 通过（2.13 G2）；限制 `qGroupSize ≤ 128`、K%128==0、尾部 N tile 完整（越界干净报错）；2.15 代码继承（未单独真机复测） | 2.13 分支 int4mm 适配提交 |

> 状态四态与「初判不支持→转支持」机制见 mars-hpcc-github §5A；本表与
> ../reports/ 清单、KNOWN-ISSUES.md 互相引用。

## 反哺去向（经验沉淀记录）

| 日期 | 类别 | 目标技能 | 经验摘要 |
|---|---|---|---|
| 2026-12-16 | ① 项目技能 | `mars-hpcc-torch` | cu-bridge cmake_hpcc 吞 make 退出码 → 门禁三件（RC+日志级 Error 检测+mtime/nm）；2.15 scikit-build-core `_C.so` install 陷阱；where P0 launcher 分派语义教训 |
| 2026-12-16 | ② 平台技能 | `mars-hpcc-torch` / `mars-hpcc-offline-build` | hctlass 头包含顺序（cu-bridge shim 宏禁 bf16 转换）、WQUANT4 qGroupSize 上限、K%128/N tile 约束；gitlink-only 子模块离线填充 |
| 2026-12-24 | ③ 项目规范技能 | `mars-hpcc-github` | 本仓库按 2026-12-24 版规范完成十节 README + mars/ 目录 + 红线清理适配（多分支批量适配实践） |
| 2026-12-25 | ① 项目技能 | `mars-hpcc-torch` | main 线（上游 main 2.17.0a0）实机坑：nccl2 新后端结构 hcclConfig_v21400 字段门控、layer_norm/group_norm param_t≠T 编译期门控（上游 2.17 新模板参数）、kineto MetadataFieldCatalog 世代对齐（USE_HPCC 传入 kineto + CUPTI-12.x 字段降级）、PEP 427/440 归一化双口径（连字符式标识 vs 点号式 wheel 本地段）——均经真机构建/验证闭环 |
