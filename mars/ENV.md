# ENV — 离线真机环境快照

移植构建与真卡验证所用离线真卡机的环境口径（事实记录，不含内网地址与
凭据；访问方式见本地运维技能）。多项目可对照本文件复用同一环境口径。

## 1. 硬件与系统

| 项 | 值 |
|---|---|
| GPU | 2× Mars GPU（64GB HBM2e，PCIe，htcore1000 架构档），350W |
| GPU 固件 | KMD 3.100.2 / BIOS 1.38.5.0 / HTHPCC 3.10.2.6（ht-smi 3.100.2） |
| 设备节点 | `/dev/htcd`（crw-rw---- root:video，507:0）；构建/运行用户须在 video 组 |
| OS | Ubuntu 22.04.5 LTS (Jammy)，内核 5.15.0-119-generic x86_64 |
| CPU / 内存 | 128 核 / 2015 GB（~2TB），swap 7G |
| 磁盘 | / 875G（LVM），构建期占用 ~230G，余 600G+ |
| 网络 | **完全离线**（外部软件源 / PyPI 均不可达）——依赖全部离线注入 |

## 2. HTHPCC SDK 3.10.2.6

- 安装：`/opt/hpcc` → 符号链接 → `/opt/hpcc-3.10.2`（60/60 deb 全部 3.10.2.6）。
  注意 `find /opt/hpcc` 不跟随符号链接会误报 0 文件。
- **htcc 编译器**：`/opt/hpcc/htgpu_llvm/bin/htcc`（**不在** `/opt/hpcc/bin`，
  后者是 hpccinfo/hcclras/ht-report 等运行时工具）；`htcc --version` →
  `htcc version 1.0.0 (a4e493749b)`。
- **cu-bridge**：`/opt/hpcc/tools/cu-bridge/`（bin 配置、cmake_module、include、
  lib）+ `/opt/hpcc/lib/lib{runtime,symbol,ToolsExt}_cu.so`；提供 nvcc→cucc→htcc
  转译与 `cmake_hpcc` / `make_hpcc` 入口。
- **hccl**：`/opt/hpcc/lib/libhccl.so`、`/opt/hpcc/include/hccl.h`、ompi
  （`/opt/hpcc/ompi`）；hccl_perf 测试在 `/opt/hpcc/tools/communication/hccl/hccl_perf/`
  （all_reduce/all_gather/alltoall/broadcast/reduce_scatter 等 11 个）。
- 其他：htsml（`share/htsml/pyhtsml-*.whl`）、hcdnn/hcblas/hcfft/hcpti 全套、
  samples、htdebuger。
- 环境配置：`/etc/profile.d/hpcc.sh`（HPCC_PATH/PATH/LD_LIBRARY_PATH）。

## 3. 宿主工具链与 Python

| 项 | 值 |
|---|---|
| gcc/g++ / make | 11.4.0 / 4.3（jammy build-essential 依赖闭包 75 deb，实装 59——离线机无预装编译器时的方案 A 路径） |
| Python | conda 3.12.11（cp312）+ venv 隔离（构建 venv 与测试 venv 分离） |
| 构建依赖 | 47 个 cp312 wheel 离线 wheelhouse（`pip install --no-index --find-links`，清单见 DEPS.md） |
| 参考包 | 官方 Mars 参照 wheel 包（tar.xz，sha256 双端核验）——一致性对照基线 |

## 4. 环境变量口径（构建与运行共用）

```bash
export HPCC_PATH=/opt/hpcc
export PATH=$HPCC_PATH/htgpu_llvm/bin:$HPCC_PATH/tools/cu-bridge/tools:$HPCC_PATH/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/lib:$HPCC_PATH/htgpu_llvm/lib:$HPCC_PATH/ompi/lib:$LD_LIBRARY_PATH
export CPLUS_INCLUDE_PATH=$HPCC_PATH/include:$(ls -d $HPCC_PATH/include/*/ | grep -vE '/(thrust|hctlass)/$' | tr '\n' ':' | sed 's/:$//')
export C_INCLUDE_PATH=$CPLUS_INCLUDE_PATH
export CUCC_CMAKE_ENTRY=2 CUCC_USE_GOPENMP=1 CUCC_TARGETS=htcore1000
export TORCH_CUDA_ARCH_LIST=8.0
export CUBRIDGE_HOME=<每次构建独立目录>   # 避免并行构建竞态
```

> `HPCC_PATH` 是部署契约：torch 运行时以 `HPCC_PATH` 是否设置判定
> USE_HPCC（未设置走 CPU 回退，不得当作 GPU 验证通过）。

## 5. GPU 冒烟基线（G0 验收）

- `ht-smi`：2× Mars GPU 正常识别。
- hccl `all_reduce_perf` 双 rank：#wrong=0，平均总线带宽 1.80–1.84 GB/s
  （1K–1M 小消息）。
- 已知现象：共享 GPU 争用时驱动 `htccCreateQueueBlock ioctl timeout` 重试后
  自愈（非缺陷）。
