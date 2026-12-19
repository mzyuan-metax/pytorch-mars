# Mars HTHPCC 移植（pytorch-mars）

> 本仓库是 PyTorch 2.13.0 的 Mars HTHPCC 移植版（hpcc SDK 3.10.2.6、编译器 htcc、通信库
> hccl、cu-bridge CUDA 兼容层），已在 Mars X201 真卡完成构建、算子精度、框架测试与质量
> 门禁全链验证。版本线标识：**torch2.13.0-hpcc3.10.2.6**（分支 `2.13`，tag
> `2.13.0-mars3.10.2.6`；产物 `torch-2.13.0+mars3.10.2.6-cp312-cp312-linux_x86_64.whl`，
> Python 3.12 / Linux x86_64）。本节为移植侧关键事项；其下的上游 PyTorch 开发指南原样保留。

> **Mars 版本**：`torch2.13.0-hpcc3.10.2.6`。

## 环境变量（构建与运行共用）

```shell
export HPCC_PATH=/opt/hpcc
export PATH=${HPCC_PATH}/htgpu_llvm/bin:${HPCC_PATH}/tools/cu-bridge/tools:${HPCC_PATH}/bin:${PATH}
export LD_LIBRARY_PATH=${HPCC_PATH}/lib:${HPCC_PATH}/ompi/lib:${LD_LIBRARY_PATH}
```

镜像环境已内置；裸机环境需显式设置，或 `source hpcc_tools/env.sh`（源码树内提供）。
Mars 栈保留 PyTorch 的 `torch.cuda` 设备命名空间（CUDA 兼容语义）——`.cuda()` 是标准
PyTorch API 用法，底层设备栈为 hpcc。

## 构建

- 官方入口：`bash hpcc_tools/build_and_run.sh --hpcc_path /opt/hpcc/ --py_setup_cmd bdist_wheel --max_jobs $(nproc)`
  （约 2 GB 内存/job，`--max_jobs` 按核数/内存调整；磁盘 ≥40 GB）。
- 编译链：cu-bridge 提供 CUDA 兼容链（`nvcc` 接口 → cu-bridge `cucc` 包装器 → `htcc`
  设备编译器）；CMake 入口 `CUCC_CMAKE_ENTRY=2`；目标架构 `CUCC_TARGETS=htcore1000`
  （可用 `PYTORCH_BUILD_ARCH` 覆盖）；设备侧 C++17（cu-bridge 呈现 CUDA 11.6）/ 宿主侧
  C++20（`-Xcompiler -std=c++20` 透传）；CUDA 接口版本 11.6、cuDNN 8.4（卷积走 v7 路径）。
- 版本后缀机制：环境变量 `PYTORCH_HPCC_VERSION`（默认 3.10.2.6）经
  `tools/generate_torch_version.py` 注入本地版本段（基础版本号来自仓库根 `version.txt`）。
- 离线依赖：预置依赖 wheel 目录后
  `python -m pip install --no-index --find-links <依赖目录> numpy cmake ninja ...`
  离线安装（本发布采用此方式，依赖 47 个 cp312 wheel）。
- 安装验证：`pip install --no-index --no-deps dist/torch-*.whl` 后
  `python -c "import torch; print(torch.ones(2).cuda())"` 应输出
  `tensor([1., 1.], device='cuda:0')`。

## 排障（实机踩坑 → 规避）

- 报缺少 SDK 头文件（如 `hc_runtime_types.h`）：该头位于 `${HPCC_PATH}/include/hcr/`
  子目录——宿主编译器 include 路径需覆盖 SDK include 全部子目录：
  `export CPLUS_INCLUDE_PATH=${HPCC_PATH}/include:${HPCC_PATH}/include/hcr:${CPLUS_INCLUDE_PATH}`
  （htcc 有内置路径兜底，宿主 g++ 编译 TU 时需要）。
- 子模块为空（仅 gitlink 占位）导致 CMake 配置阶段报子模块不完整：需以完整对象库离线
  填充（离线环境无法联网克隆）；在仓库根目录执行
  `git submodule sync && git submodule update --init --recursive`。

## 验证状态（真卡实测，G0–G4 全链）

- 算子精度（G2）：**445 PASS / 0 FAIL**（78 算子 × fp32/fp16/bf16 × S/M，TF32 关闭）；
  稳定性全 PASS（含双卡与 hccl 分布式）。
- 框架测试（G3）：**152/152 通过**；P0 102/102、P1 50/50；覆盖率 C2 52.19%、C3 98.8%；
  框架缺陷 0。
- 一致性（G4）：与官方参照 wheel 对照 torch.ops schema **4362=4362 全等**；质量门禁
  三方签署批准、无否决项。
- int4mm 适配（净新增益，超参照基线）：官方参照包的 int4mm（`_weight_int4pack_mm` 等）
  本身即缺口；本工程在 Mars hctlass 栈上完成 W4A16 int4mm 实做（`hctlassGemmScale`
  WQUANT4 groupwise），真卡 G2 验证 **24/24 通过**（以 CPU 参考实现为唯一 ground
  truth）。限制：`qGroupSize ≤ 128`（更大值运行时干净报错）。

## 已知缺口（如实记录）

- **fp8×fp8 家族**（RowwiseScaledMM / ScaledGroupMM）：Mars 硬件不支持 fp8×fp8（上游为
  sm90 专用路径）；调用时干净报错、不影响其他功能。
- **AsyncMM**（async_input_mm 等对称内存异步算子）：深绑 sm90 TMA warp-specialized 架构，
  Mars X201（sm80）无法承载；hccl 亦无 NCCL 风格细粒度 chunk-signal/wait 原语。平台/
  架构限制，待 Mars 栈成熟。
- **GroupMM（bf16 grouped mm）**：fallback 路径可用（per-group 计算，数值正确、性能低于
  fast path）；bf16 fast path 为 SDK 3.10.2.6 能力缺口（hctlassContiguousGroupedGemm
  不支持 bf16×bf16），已文档化。
- **torch.compile / AOTInductor**：支持面不完整（triton 生态包未随核心 wheel 分发）；
  核心 eager 训练/推理主路径不受影响。

## 相关技能

本地技能：`mars-hpcc-torch`（框架移植方法论）、`mars-hpcc-offline-build`（离线真卡构建）、
`mars-hpcc-github`（发布规范）。

---

# Scratch Space

Use `agent_space/` (git-ignored, at repo root) for temporary scripts, scratch files, and throwaway experiments. Do not commit files from this directory.

# PR Review

When asked to review a PR, always use the /pr-review skill.

# Environment

If any tool you're trying to use (pip, python, spin, etc) is missing, check for
a `.venv` directory in the project root or its parent directory. If found,
activate it and retry. If no `.venv` is found, stop and ask the user if an
environment is needed. Do NOT try to find alternatives or install these tools.

# CI Docker Images

The `.ci/docker/` directory is content-hashed to determine whether Docker images
need rebuilding. Any file change inside `.ci/docker/` (including the README)
changes the hash and triggers a full Docker image rebuild. Do not make changes
in this directory unless you intend to rebuild Docker images. When Docker builds
are broken (e.g., due to an upstream Ubuntu outage), avoid touching this
directory so you don't force a rebuild against the broken state.

# Build

Always check local memory for build configuration (env vars, incremental-build shortcuts, etc.) before running the build, and apply what you find. If nothing applicable is in memory, ask the user.
All build (both codegen, C++ and python) is done via `pip install -e . -v --no-build-isolation`.
You should NEVER run any other command to build PyTorch.

# Testing

Use our test class and test runner:

```
from torch.testing._internal.common_utils import run_tests, TestCase

class TestFeature(TestCase):
    ...

if __name__ == "__main__":
    run_tests()
```

To test Tensor equality, use assertEqual.
For tests over multiple inputs, use the `@parametrize` decorator.
For any test that checks numerics of the on-device implementation, use `instantiate_device_type_tests` to write device-generic tests.

# Linting

Only use commands provided via `spin` for linting.
Use `spin help` to list available commands.
Generally, use `spin lint` as to run the lint and `spin fixlint` to apply automatic fixes.

When the user asks you to commit or amend, run `lintrunner -a` before creating
the commit. Fix any lint errors it reports, then commit.

# Commit messages

Don't commit unless the user explicitly asks you to.

When writing a commit message, don't make a bullet list of the individual
changes. Instead, if the PR is large, explain the order to review changes
(e.g., the logical progression), or if it's short just omit the bullet list
entirely.

The commit message should be clear, informative, and have a Test Plan section
that describes how you tested the change. If you are fixing a bug, the commit
message must explain the root cause of the bug and how the fix works.
If there were multiple potential paths you could have taken, please call them
out succinctly and justify the one you took.

When describing the testing strategy in a commit message, include the literal
commands that were run in fenced Markdown code blocks.

Disclose that the PR was authored with an AI assistant.

When the user asks you to amend a commit, check whether the commit message
still accurately describes the changes. If it doesn't and the commit is not a
ghstack commit, update the message. For ghstack commits, amending the message
is a no-op, so just remind the user to update the PR description if needed.

If a commit message contains `ghstack-source-id` or `Pull-Request` trailers,
you MUST preserve them when rewriting or splitting commit messages. ghstack
will update the source id automatically when needed.

# ghstack Workflow

ghstack commits follow a different workflow than the conventional GitHub branch
and PR workflow. First identify whether you're on a ghstack commit:

- If HEAD is a detached commit, you are almost certainly in a ghstack flow.
- If the commit message contains a `ghstack-source-id` trailer, it is an
  existing ghstack commit.
- If the commit is associated with a remote branch like `origin/gh/USERNAME/N`,
  it is likely a ghstack commit (imperfect signal: local amends without a push
  can desync this).

Rules for working with ghstack:

- **Don't amend unless asked.** If the user asks you to work on a ghstack
  commit, leave changes uncommitted so the user can review with `git diff`.
  Only amend into the commit if the user explicitly asks you to amend or to
  submit it directly.
- **Submitting.** Run `ghstack` to submit. When only working on a single
  commit, use `ghstack --no-stack` to avoid updating the rest of the stack and
  burning unnecessary CI. Use a full `ghstack` when you're intentionally
  updating CI for the whole stack.
- **Preserve metadata trailers.** When editing a commit message, never delete
  `Pull-Request:` or `ghstack-source-id:` trailers. Always re-read them from
  HEAD each time you compose an amend — never reuse a saved/cached message
  body, since `ghstack` rewrites `ghstack-source-id` on every push and a
  stale trailer will clobber HEAD's current one. If you modified the commit
  message, run `ghstack -u` afterwards to push the updated PR description.
- **Never push directly.** Do not `git push` to branches, and never directly
  modify the `gh/USERNAME/N` branches — ghstack manages those.
- **Finding the PR.** If the user asks to pull CI results or code review for a
  ghstack commit, get the PR URL from the `Pull-Request` trailer in the commit
  message. Use `gh` CLI to fetch status/comments from there.
- **Editing earlier commits / splitting.** Treat it like a normal stack of
  commits (use `git rebase`, etc.). Commits that keep their metadata trailers
  stay associated with their existing PRs; commits without trailers will get a
  fresh PR on submit. A full `ghstack` run is usually appropriate here.

# Coding Style Guidelines

Follow these rules for all code changes in this repository:

- Minimize comments; be concise; code should be self-explanatory and self-documenting.
- Comments should be useful, for example, comments that remind the reader about
  some global context that is non-obvious and can't be inferred locally.
- Don't make trivial (1-2 LOC) helper functions that are only used once unless
  it significantly improves code readability.
- Prefer clear abstractions. State management should be explicit.
  For example, if managing state in a Python class: there should be a clear
  class definition that has all of the members: don't dynamically `setattr`
  a field on an object and then dynamically `getattr` the field on the object.
- Match existing code style and architectural patterns.
- Assume the reader has familiarity with PyTorch. They may not be the expert
  on the code that is being read, but they should have some experience in the
  area.
- ASCII only in newly added code comments. Do not introduce Unicode characters
  (e.g., smart quotes, em dashes, arrows, non-ASCII letters) in new comments.
  Leave preexisting Unicode in untouched comments alone; only enforce this for
  comments you are adding or rewriting.

If uncertain, choose the simpler, more concise implementation.

# cuda.bindings Error Checking

Use `torch.cuda._utils._check_cuda_bindings` to error-check `cuda.bindings`
runtime calls. Do not write inline error-checking helpers.

# Dynamo Config

Use `torch._dynamo.config.patch` for temporarily changing config. It can be used as a decorator on test methods or as a context manager:

```python
# Good - use patch as decorator on test method
@torch._dynamo.config.patch(force_compile_during_fx_trace=True)
def test_my_feature(self):
    # test code here
    pass

# Good - use patch as context manager
with torch._dynamo.config.patch(force_compile_during_fx_trace=True):
    # test code here
    pass

# Bad - manual save/restore
orig = torch._dynamo.config.force_compile_during_fx_trace
try:
    torch._dynamo.config.force_compile_during_fx_trace = True
    # test code here
finally:
    torch._dynamo.config.force_compile_during_fx_trace = orig
```

# Fixing B950 line too long in multi-line string blocks

If B950 line too long triggers on a multi-line string block, you cannot fix it by
putting # noqa: B950 on that line directly, as that would change the meaning of the
string, nor can you fix it by line breaking the string (since you need the string
to stay the same).  Instead, put # noqa: B950 on the same line as the terminating
triple quote.

Example:

```
    self.assertExpectedInline(
        foo(),
        """
this line is too long...
""",  # noqa: B950
    )
```

# Logging and Structured Tracing

When adding debug logging for errors or diagnostic info, consider two user personas:

1. **Local development**: Users run locally and can access files on disk
2. **Production jobs**: Users can only access logs via `tlparse` from structured traces

For production debugging, use `trace_structured` to log artifacts:

```python
from torch._logging import trace_structured

# Log an artifact (graph, edge list, etc.)
trace_structured(
    "artifact",
    metadata_fn=lambda: {
        "name": "my_debug_artifact",
        "encoding": "string",
    },
    payload_fn=lambda: my_content_string,
)
```

To check if structured tracing is enabled (for conditional messaging):

```python
from torch._logging._internal import trace_log

if trace_log.handlers:
    # Structured tracing is enabled, suggest tlparse in error messages
    msg += "[Use tlparse to extract debug artifacts]"
```

**Best practices for error diagnostics:**

- Always log to `trace_structured` for production (no runtime cost if disabled)
- If you're dumping debug info in the event of a true internal compiler exception,
  you can also consider writing to local files for local debugging convenience
- In error messages, tell users about both options:
  - Local files: "FX graph dump: min_cut_failed_graph.txt"
  - Production: "Use tlparse to extract artifacts" (only if tracing enabled)
- Use `_get_unique_path()` pattern to avoid overwriting existing debug files

# cuda::ptx

When using `<cuda/ptx>` typed wrappers for PTX instructions:

- **Namespace**: Inside `namespace at::native`, unqualified `cuda::ptx` resolves
  to the sibling `at::cuda` namespace. Always use `::cuda::ptx` or alias it:
  `namespace ptx = ::cuda::ptx;`
- **Include conflicts**: The monolithic `<cuda/ptx>` header can fail when included
  alongside heavy PyTorch headers (e.g. `Loops.cuh`) due to CCCL bugs in
  transitive headers like `cp_async_bulk_tensor.h`. Workaround: put kernels using
  `<cuda/ptx>` in a separate `.cu` file with minimal includes.
- **mbarrier_try_wait_parity is non-blocking**: `ptx::mbarrier_try_wait_parity()`
  returns `bool` (tries once). You must wrap it in a spin loop:
  `while (!ptx::mbarrier_try_wait_parity(mbar, parity)) {}`
- **Half/BFloat16 types**: `cuda::ptx` overloads use CUDA native types (`__half`,
  `__nv_bfloat16`), not PyTorch wrappers (`c10::Half`, `c10::BFloat16`).
  Use `reinterpret_cast` at the call site.
- **cp_async_bulk_wait_group**: Takes a compile-time constant via
  `ptx::n32_t<N>{}`, not a runtime integer.
- **Mbarrier smem**: Mbarrier memory must never alias with data targeted by TMA
  operations. Place mbarriers in a separate smem region from data buffers.
