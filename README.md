# pytorch-mars

[中文版](README_CN.md)

## 1. Overview

PyTorch is a Python package that provides two high-level features: tensor
computation (like NumPy, with strong GPU acceleration) and deep neural
networks built on a tape-based autograd system. This project is the Mars
HTHPCC-supported version of PyTorch: adapted from the official PyTorch
upstream main baseline (version.txt `2.17.0a0`) to the Mars HTHPCC software
stack (htcc compiler, hccl communication library, cu-bridge CUDA
compatibility layer), with the build and real-hardware verification completed
on Mars GPU (functional 27/27, distributed 5/5, CA-1 smoke 14/14). The device
namespace keeps the standard PyTorch `torch.cuda` API (CUDA-compatible
semantics).

> Upstream source: [pytorch/pytorch](https://github.com/pytorch/pytorch)
> (BSD-style license, see [LICENSE](LICENSE)).

### Versions

| Upstream version | Branch | Status | Highlights |
|---|---|---|---|
| 2.0.0 | `2.0` | Released | cp310 historical baseline |
| 2.4.0 | `2.4` | Released | Functional 27/27 + distributed 5/5 |
| 2.6.0 | `2.6` | Released | 2.4 adaptation-layer three-way merge |
| 2.8.0 | `2.8` | Released | Toolchain re-adaptation |
| 2.10.0 | `2.10` | Released | Historical baseline re-adaptation |
| 2.13.0 | `2.13` | Released | G0–G4 full-chain gate; int4mm converted to supported |
| 2.13.1 | `2.13` | Released | 2.13-line patch baseline |
| 2.14.0 | `2.14` | Released | 2.13 adaptation-layer three-way merge; functional 27/27 + distributed 5/5 + CA-1 14/14 |
| 2.15.0 | `2.15` | Released | Distributed enabled; functional 27/27 + distributed 5/5 + CA-1 14/14 |
| 2.17.0a0 (upstream main) | `main` | This branch | Upstream main baseline + Mars HTHPCC adaptation (unreleased) |

> Version lines and release identifiers (including SDK versions) are carried
> by [AGENTS.md](AGENTS.md), tags, and
> [mars/docs/PORT-HISTORY.md](mars/docs/PORT-HISTORY.md); this section lists
> upstream versions only.

## 2. Features

**Supported**:

- Tensor computation and autograd (fp32/fp16/bf16; GPU via the hpcc backend,
  `torch.cuda` namespace kept)
- Core operator coverage: elementwise / activation / transcendental /
  reduction / matmul / conv / indexing, etc. (real-hardware GPU-vs-CPU
  comparison verification)
- Mixed precision: fp16/bf16 autocast (`torch.autocast("cuda", ...)`)
- Distributed: traditional ProcessGroupNCCL backend (hccl) — all_reduce /
  all_gather / broadcast / two-GPU training parameter sync (torchrun)
- Training loops and bit-exact checkpoint round-trips
- CUDA extension via two paths (setuptools packaging + JIT compile) and the
  libtorch C++ API (see [mars/samples/](mars/samples/))
- layer_norm / group_norm standard paths (the hpcc opt path is compile-time
  gated when param_t differs from T; functionality unaffected)

**Not supported / known limitations** (details in [AGENTS.md](AGENTS.md) §7
and [mars/reports/](mars/reports/)):

- fp8×fp8 GEMM (RowwiseScaledMM/ScaledGroupMM): not supported by the
  hardware; clean runtime error
- GroupMM bf16 fast path: SDK capability gap; fallback path numerically
  correct with degraded performance
- sm90-class features such as AsyncMM (TMA/CUtensorMap): architecture
  mismatch, gated off under USE_HPCC
- torchcomms / nccl2 new backend and the symm_mem subset: hccl/hcpti
  capability gaps; compile-gated or cleanly degraded (the traditional
  ProcessGroupNCCL backend remains available)
- SDMA fast path (hcclAllReduceExt class): not yet ported to the nccl2 new
  backend structure (performance aspect; follow-up iteration)
- torch.compile / AOTInductor: incomplete support surface (triton ecosystem
  packages are not distributed with the core wheel); the eager main path is
  unaffected
- special.i1/i1e CUDA Half/BFloat16: clean error (existing handling of
  upstream latent defect ACL-12239)

## 3. Capabilities

- Training/inference main path (eager): tensor ops, nn modules, optimizers,
  loss functions
- Mixed-precision training (autocast fp16/bf16)
- Distributed data parallelism and parameter sync (hccl backend, torchrun)
- cpp_extension / libtorch ecosystem (CUDA extension via both packaging and
  JIT paths)

**Test coverage**:

| Coverage category | Coverage | List |
|---|---|---|
| Operators | Operator accuracy 13/13 + torch.where bit-exact 4/4 PASS (GPU vs CPU, TF32 off) | [ops-coverage.md](mars/reports/ops-coverage.md) |
| Function API | Functional 27/27, distributed 5/5, CA-1 smoke 14/14 — all PASS (support rate 100% within the verification scope; wheel self-check fully passed) | [api-coverage.md](mars/reports/api-coverage.md) |

> Categories not involved are not listed. Unsupported items and reasons are
> in the list files above; per-item data and methods in
> [AGENTS.md](AGENTS.md) §6.

## 4. Prompt

Copy the following prompt to an AI agent (full version and constraints in
[mars/PROMPT.md](mars/PROMPT.md)):

```text
Install and verify pytorch-mars on a Mars HTHPCC real-hardware machine. Execute
in order, report the result of each step, and stop on the first failure:
1. Detect the environment: confirm the Mars GPU with ht-smi; htcc --version and
   libhccl.so present (SDK layout in mars/ENV.md);
2. Get the source: clone this repo and check out the target branch, init
   submodules (offline environments: fill gitlink-placeholder submodules);
3. Build: set HPCC_PATH and the cu-bridge environment, then
   bash mars/scripts/build.sh <branch-tag> <jobs> direct;
4. Install: pip install --no-index --no-deps dist/<wheel>;
5. Verify: import torch CUDA smoke + python mars/tests/functional_test.py
   2.17.0a0 + torchrun two-GPU dist_test.
```

## 5. Build

```bash
git submodule sync && git submodule update --init --recursive
python setup.py bdist_wheel
```

> Detailed steps, environment, and caveats: [mars/QUICK_START.md](mars/QUICK_START.md);
> dependencies: section 8 below.

## 6. Verify

```bash
pip install --no-index --no-deps dist/torch-2.17.0a0+torch2.17.0a0.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl
python -c "import torch; print(torch.__version__); print(torch.ones(2).cuda())"
python mars/tests/functional_test.py 2.17.0a0
torchrun --nproc_per_node=2 mars/tests/dist_test.py
```

> Detailed verification conditions and usage: [mars/QUICK_START.md](mars/QUICK_START.md);
> per-item lists: [mars/reports/](mars/reports/).

## 7. Run Demo

```bash
bash mars/samples/libtorch_demo/run_libtorch_demo.sh
bash mars/samples/cpp_extension_cuda_demo/run_cpp_extension_cuda_demo.sh
```

> Detailed run instructions: [mars/QUICK_START.md](mars/QUICK_START.md); demo
> cases: [mars/samples/](mars/samples/).

## 8. Requirements

**Hardware**: Mars GPU (verification environment 2× 64GB; a single GPU suffices
for functional verification, distributed testing requires two).

**Software baseline**: HTHPCC SDK ≥ 3.10.2.6 (incl. htcc compiler, cu-bridge,
hccl/hcdnn/hcblas/hcpti); Linux x86_64; GPU driver (KMD) installed with the
`/dev/htcd` device node available (user in the video group).

**Key dependencies** (full exact versions in [mars/DEPS.md](mars/DEPS.md);
installation via `mars/scripts/install_deps.sh`):

| Dependency | Version | Notes |
|---|---|---|
| Python | 3.12 (cp312) | Build and runtime (this branch's wheel targets cp312) |
| HTHPCC SDK (hpcc) | ≥ 3.10.2.6 | Compiler / cu-bridge / communication and math libraries |
| gcc/g++ + make | 11.4 / 4.3 (Ubuntu 22.04 baseline) | Host compilation |
| numpy / cmake / setuptools etc. build deps | see DEPS.md | Offline wheelhouse |

## 9. Release Status

Version branches are released per tag (see the Releases page; release
identifiers and wheel checksums in [AGENTS.md](AGENTS.md) §1 and
[mars/docs/PORT-HISTORY.md](mars/docs/PORT-HISTORY.md)). This branch (`main`)
is the upstream-main baseline adaptation line: the wheel has been built and
real-hardware verified; its release will be announced separately. Licensing
and citation: see [LICENSE](LICENSE) (BSD-style); if this work helps your
research, please cite the original work (upstream bibtex in
[README_PYTORCH.md](README_PYTORCH.md)).

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.