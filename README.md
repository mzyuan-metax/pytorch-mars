# pytorch-mars

[中文版](README_CN.md)

## 1. Overview

PyTorch is an open-source machine learning framework providing two high-level
capabilities: tensor computation (NumPy-like, with strong GPU acceleration)
and deep neural networks built on a tape-based autograd system. This
repository is the Mars HTHPCC port of PyTorch:

1. **Baseline**: adapted from the official PyTorch v2.16.0 source tree.
2. **Target stack**: the Mars HTHPCC software stack — htcc compiler, hccl
   communication library, cu-bridge CUDA compatibility layer.
3. **Verification**: code port completed on the 2.16 baseline; build and
   real-hardware verification are pending. The 2.15 line completed the
   full-chain closed loop on real Mars GPUs (see the version matrix).
4. **Compatibility**: the standard PyTorch `torch.cuda` device namespace is
   preserved (CUDA-compatible semantics).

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
| 2.15.0 | `main` | Current main | main = latest ported version line: carries the 2.15.0 adaptation (aligned 2026-12-31 per owner decision) |
| 2.16.0 | `2.16` | This branch | Ported from the 2.15 adaptation line (three-way merge onto the official v2.16.0 baseline); build/real-hardware verification pending |
| 2.17.0a0 (upstream main) | `main-2.17-archive` | Archived | Former main line (upstream-main baseline, unreleased); archived 2026-12-31 as the alignment rollback anchor |

> Version lines and release identifiers (including SDK versions) are carried
> by [AGENTS.md](AGENTS.md) and tags; this section lists upstream versions
> only.

## 2. Features

**Supported**:

- Tensor computation and autograd (fp32/fp16/bf16; GPU via the hpcc backend,
  `torch.cuda` namespace kept)
- Core operator accuracy matrix: add / matmul / conv2d / softmax / layer_norm
  / reduce / cat / embedding / relu / silu, etc. × fp32/fp16 (real-hardware
  GPU-vs-CPU comparison)
- int4mm (W4A16, `_weight_int4pack_mm`): hctlass WQUANT4 groupwise
  implementation (net gain beyond the reference baseline; constraint
  `qGroupSize ≤ 128`)
- Mixed precision: fp16/bf16 autocast (`torch.autocast("cuda", ...)`)
- Distributed: NCCL backend via hccl (2.15 line: traditional
  ProcessGroupNCCL backend verified — all_reduce / all_gather / broadcast /
  dual-GPU training parameter sync; on the 2.16 baseline upstream removed
  the traditional backend — the nccl2 backend carries the hpcc gating,
  real-hardware availability pending verification)
- Training loops and bit-exact checkpoint round-trips
- CUDA extensions via two paths (setuptools packaging + JIT compile) and the
  libtorch C++ API (see [mars/samples/](mars/samples/))

**Not supported / known limitations** (details in [AGENTS.md](AGENTS.md) §7
and [mars/reports/](mars/reports/)):

- fp8×fp8 GEMM (RowwiseScaledMM/ScaledGroupMM): not supported by the Mars
  hardware (upstream sm90-only path); clean runtime error
- GroupMM bf16 fast path: SDK capability gap; the fallback path is
  numerically correct with degraded performance
- sm90-class features such as AsyncMM (TMA/CUtensorMap): architecture
  mismatch, gated off under USE_HPCC
- symm_mem NCCL/CUDA backend: hcpti lacks driver API handle
  export/import — clean degradation (unchanged); the nccl2 backend (the
  only NCCL backend on the 2.16 baseline) carries hpcc config-field
  gating — real-hardware availability pending verification
- torch.compile / AOTInductor: incomplete support surface (the triton
  ecosystem is not distributed with the core wheel); the eager main path is
  unaffected
- special.i1/i1e CUDA Half/BFloat16: clean error (upstream latent defect
  ACL-12239 + jiterator disabled under hpcc)

## 3. Functionality

1. Training/inference main path (eager): tensor operations, nn modules,
   optimizers, loss functions
2. Mixed-precision training (autocast fp16/bf16) and quantized inference
   (int4mm W4A16 implementation)
3. Distributed data parallel and parameter synchronization (hccl backend,
   launched via torchrun)
4. Model quantization workflow: weight int4 packing
   (`_convert_weight_to_int4pack_mm`) + W4A16 GEMM
5. cpp_extension / libtorch ecosystem (CUDA extension JIT and packaging
   paths)

**Test coverage**:

| Coverage category | Coverage | List |
|---|---|---|
| Operators | 13 accuracy items × fp32/fp16 all pass within the verification scope + torch.where bit-exact + int4mm 24/24 (converted to supported) | [ops-coverage.md](mars/reports/ops-coverage.md) |
| Function API | 46/46 (functional 27 + distributed 5 + CA-1 14), support rate 100% | [api-coverage.md](mars/reports/api-coverage.md) |

> Categories not covered by this project are not listed as rows. See each
> list file for unsupported items and their reasons; see
> [AGENTS.md](AGENTS.md) §6 for per-item data and methodology. Coverage
> numbers are the 2.15 line real-hardware baseline (r27); the 2.16 line is
> pending real-hardware verification.

## 4. Prompt

Copy the following prompt to an AI agent (full version and constraints:
[mars/PROMPT.md](mars/PROMPT.md)):

```text
Install and verify pytorch-mars on a Mars HTHPCC real-hardware machine;
execute in order, report the result of each step, and stop on failure:
1. Detect the runtime environment: confirm the Mars GPU with ht-smi;
   htcc --version and libhccl.so are in place (SDK layout: mars/ENV.md);
2. Fetch the source: git clone this repository + the target version branch
   and initialize submodules (in offline environments, watch for gitlink
   placeholder submodules);
3. Build: set up HPCC_PATH and the cu-bridge environment, then run
   bash mars/scripts/build.sh <version> <jobs> direct;
4. Install: pip install --no-index --no-deps dist/<wheel>;
5. Run verification: import torch CUDA smoke +
   python mars/tests/functional_test.py <version> + torchrun dual-GPU
   dist_test.
```

## 5. Build

```bash
git submodule sync && git submodule update --init --recursive
python setup.py bdist_wheel
```

> Detailed steps, environment, and caveats:
> [mars/QUICK_START.md](mars/QUICK_START.md); dependencies: section 8.

## 6. Verify

```bash
pip install --no-index --no-deps dist/torch-2.16.0+torch2.16.0.hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl
python -c "import torch; print(torch.__version__); print(torch.ones(2).cuda())"
python mars/tests/functional_test.py 2.16.0
torchrun --nproc_per_node=2 mars/tests/dist_test.py
```

> Detailed verification conditions and usage:
> [mars/QUICK_START.md](mars/QUICK_START.md); per-item lists:
> [mars/reports/](mars/reports/).

## 7. Run (Demo)

```bash
bash mars/samples/libtorch_demo/run_libtorch_demo.sh
bash mars/samples/cpp_extension_cuda_demo/run_cpp_extension_cuda_demo.sh
```

> Detailed run instructions: [mars/QUICK_START.md](mars/QUICK_START.md);
> Demo cases: [mars/samples/](mars/samples/).

## 8. Requirements

**Hardware**: Mars GPU (verification environment: 2× 64GB; a single card is
sufficient for functional verification, distributed requires two cards).

**Software baseline**: HTHPCC SDK ≥ 3.10.2.6 (including the htcc compiler,
cu-bridge, hccl/hcdnn/hcblas/hcpti); Linux x86_64; GPU driver (KMD) installed
and the `/dev/htcd` device node available (user in the video group).

**Key dependencies** (full exact versions: [mars/DEPS.md](mars/DEPS.md);
install via `mars/scripts/install_deps.sh`):

| Dependency | Version | Notes |
|---|---|---|
| Python | 3.12 (cp312) | Build and run (this branch's wheel targets cp312) |
| HTHPCC SDK (hpcc) | ≥ 3.10.2.6 | Compiler / cu-bridge / communication and math libraries |
| gcc/g++ + make | 11.4 / 4.3 (Ubuntu 22.04 baseline) | Host compilation |
| Build dependencies (numpy/cmake/setuptools, etc.) | see DEPS.md | 47 offline wheels (wheelhouse) |

## 9. Release status

Each version is released per tag with the prebuilt wheel attached; see the
[Releases](../../releases) page. The 2.16 line has no release yet (pending
real-hardware verification). This branch's release identifier and wheel
checksum: [AGENTS.md](AGENTS.md) §1 and
[mars/docs/PORT-HISTORY.md](mars/docs/PORT-HISTORY.md).

License and citation: see [LICENSE](LICENSE) (BSD-style); if this work helps
your research, please cite the original work (upstream bibtex:
[README_PYTORCH.md](README_PYTORCH.md)).

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.