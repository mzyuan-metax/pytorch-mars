#!/usr/bin/env python3
"""Functional test for the pytorch-mars 2.14 branch (upstream v2.14.0
baseline, version.txt 2.14.0a0, wheel torch-2.14.0a0+torch2.14.0a0.hpcc3.10.2.6-...).

Run conditions (mars/tests/ runner reproducibility gate):
  - run inside the venv with the built wheel installed;
  - HPCC_PATH must be set (deployment contract: unset -> torch falls back to
    CPU and results must NOT be treated as GPU verification);
  - CUDA_VISIBLE_DEVICES controls visible GPUs (default expects 2 visible;
    the device_count check asserts exactly 2).

Usage: python functional_test.py [expected_version_base]
  e.g.  python functional_test.py 2.14.0a0

Runs on real Mars GPU (HTHPCC). Covers:
  1. smoke / version metadata (CA-1 style)
  2. torch.where P0 regression class (bit-exact GPU vs CPU)
  3. operator accuracy matrix (GPU vs CPU, fp32/fp16)
  4. training loop (loss decrease, backward, optimizer)
  5. checkpoint round-trip (bit-exact)
  6. autocast (version-aware API)

实跑记录：2026-12-25 远程实跑（Mars GPU 双卡，HTHPCC 3.10.2.6）27/27 PASS；
远程实跑命令与结果见 AGENTS.md §6 验证状态。

Exit code: 0 = all pass, 1 = any fail.
"""
import math
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

EXPECTED_BASE = sys.argv[1] if len(sys.argv) > 1 else None
PASS = 0
FAIL = 0
FAILURES = []


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS {name}")
    else:
        FAIL += 1
        FAILURES.append(name)
        print(f"  FAIL {name}  {detail}")


def section(s):
    print(f"\n=== {s}", flush=True)


def version_tuple():
    parts = torch.__version__.split("+")[0].split(".")
    try:
        return tuple(int(p) for p in parts[:3])
    except ValueError:
        return (0, 0, 0)


# ---------------------------------------------------------------- 1. smoke
section("smoke / version")
v = torch.__version__
print(f"  torch.__version__ = {v}")
print(f"  torch.version.cuda = {torch.version.cuda}")
print(f"  torch.backends.cudnn.version() = {torch.backends.cudnn.version()}")
check("version_base", EXPECTED_BASE is None or v.startswith(EXPECTED_BASE), v)
# mars version identifier: hyphen form "<framework><ver>-hpcc<SDK>" (2.14
# line, e.g. torch2.14.0a0-hpcc3.10.2.6); the wheel filename/METADATA local
# segment is normalized by PEP 427/440 to dot form
# ("+torch2.14.0a0.hpcc3.10.2.6"), so match the SDK-suffixed token rather
# than the separator. Legacy "+mars<SDK>" kept for older branches (2.0-2.13).
check("mars_suffix", ("+mars3.10.2.6" in v) or ("hpcc3.10.2.6" in v), v)
check("cuda_available", torch.cuda.is_available())
check("cuda_version_11_6", torch.version.cuda == "11.6", str(torch.version.cuda))
check("device_count_2", torch.cuda.device_count() == 2,
      str(torch.cuda.device_count()))
dev = torch.device("cuda:0")
torch.manual_seed(0)
# Fair-comparison methodology (same as 2.13 G2): disable TF32 so GPU fp32
# results are comparable to CPU fp32 references at tight tolerances.
torch.backends.cudnn.allow_tf32 = False
if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
    torch.backends.cuda.matmul.allow_tf32 = False

# ------------------------------------------------------- 2. where P0 class
section("torch.where P0 regression class (bit-exact)")
# scalar probe (the exact 2.13 P0 repro): x=[1,2,3.14159,-1], c all True
xs = [1.0, 2.0, 3.14159, -1.0]
for dt_name, dt in [("fp32", torch.float32), ("fp16", torch.float16)]:
    x = torch.tensor(xs, device=dev, dtype=dt)
    c = torch.ones(4, dtype=torch.bool, device=dev)
    r = torch.where(c, x, x)
    check(f"where_scalar_{dt_name}", torch.equal(r.cpu(), x.cpu()),
          f"got {r.cpu().tolist()} want {xs}")
# mixed selector, large n, bit-exact vs CPU
xf = torch.randn(100000, device=dev)
cf = (torch.rand(100000, device=dev) > 0.5)
yf = xf * 2
rg = torch.where(cf, xf, yf)
rc = torch.where(cf.cpu(), xf.cpu(), yf.cpu())
check("where_large_bitexact_fp32", torch.equal(rg.cpu(), rc))
# negative-fraction corruption detector (max(0,trunc) signature)
xn = torch.tensor([-0.5, -1.5, 0.25, 3.75], device=dev)
cn = torch.ones(4, dtype=torch.bool, device=dev)
rn = torch.where(cn, xn, xn)
check("where_negative_values", torch.equal(rn.cpu(), xn.cpu()),
      f"got {rn.cpu().tolist()}")

# ------------------------------------------------------ 3. operator matrix
section("operator accuracy (GPU vs CPU)")


def gpu_vs_cpu(name, make_inputs, fn, dt=torch.float32, rtol=2e-3, atol=2e-3):
    """make_inputs(device, dtype) -> args list; fn(*args) -> tensor.

    Inputs are generated ONCE on CPU and moved to GPU, so the GPU and CPU
    runs consume bit-identical inputs (independent per-device RNG would
    diverge and invalidate the comparison).
    """
    try:
        args_c = make_inputs(torch.device("cpu"), dt)
        ref = fn(*args_c)
        args_g = [a.to(dev) if torch.is_tensor(a) else a for a in args_c]
        got = fn(*args_g)
        ok = torch.allclose(got.cpu().float(), ref.float(), rtol=rtol, atol=atol)
        maxdiff = (got.cpu().float() - ref.float()).abs().max().item()
        check(name, ok, f"maxdiff={maxdiff:.3e}")
    except Exception as e:  # noqa: BLE001
        check(name, False, f"exception: {e}")


gpu_vs_cpu("add", lambda d, t: [torch.randn(64, 64, device=d, dtype=t),
                                torch.randn(64, 64, device=d, dtype=t)],
           lambda a, b: a + b)
gpu_vs_cpu("matmul", lambda d, t: [torch.randn(128, 128, device=d, dtype=t),
                                   torch.randn(128, 128, device=d, dtype=t)],
           lambda a, b: a @ b)
gpu_vs_cpu("conv2d", lambda d, t: [torch.randn(8, 3, 16, 16, device=d, dtype=t),
                                   torch.randn(4, 3, 3, 3, device=d, dtype=t)],
           lambda a, w: F.conv2d(a, w, padding=1))
gpu_vs_cpu("softmax", lambda d, t: [torch.randn(32, 50, device=d, dtype=t)],
           lambda a: F.softmax(a, dim=-1))
gpu_vs_cpu("layer_norm", lambda d, t: [torch.randn(16, 32, device=d, dtype=t)],
           lambda a: F.layer_norm(a, (32,)))
gpu_vs_cpu("sum_reduce", lambda d, t: [torch.randn(256, 128, device=d, dtype=t)],
           lambda a: a.sum(dim=0))
gpu_vs_cpu("mean_reduce", lambda d, t: [torch.randn(256, 128, device=d, dtype=t)],
           lambda a: a.mean(dim=1))
gpu_vs_cpu("cat", lambda d, t: [torch.randn(16, 8, device=d, dtype=t),
                                torch.randn(16, 8, device=d, dtype=t)],
           lambda a, b: torch.cat([a, b], dim=1))
gpu_vs_cpu("embedding", lambda d, t: [torch.randint(0, 100, (32, 5), device=d),
                                      torch.randn(100, 8, device=d, dtype=t)],
           lambda idx, w: F.embedding(idx, w))
gpu_vs_cpu("relu", lambda d, t: [torch.randn(64, 64, device=d, dtype=t)],
           lambda a: F.relu(a))
gpu_vs_cpu("silu", lambda d, t: [torch.randn(64, 64, device=d, dtype=t)],
           lambda a: F.silu(a))
# fp16 spot checks: CPU fp32 reference vs GPU fp16 (old torch versions lack
# CPU fp16 matmul; the fp32 reference is the trustworthy ground truth).
def gpu_fp16_vs_cpu_fp32(name, make_f32_inputs, fn, rtol=5e-2, atol=5e-2):
    try:
        args_c = make_f32_inputs(torch.device("cpu"), torch.float32)
        ref = fn(*args_c)
        args_g = [a.to(dev).half() for a in args_c]
        got = fn(*args_g)
        ok = torch.allclose(got.cpu().float(), ref.float(), rtol=rtol, atol=atol)
        maxdiff = (got.cpu().float() - ref.float()).abs().max().item()
        check(name, ok, f"maxdiff={maxdiff:.3e}")
    except Exception as e:  # noqa: BLE001
        check(name, False, f"exception: {e}")


gpu_fp16_vs_cpu_fp32("matmul_fp16",
                     lambda d, t: [torch.randn(64, 64, device=d, dtype=t),
                                   torch.randn(64, 64, device=d, dtype=t)],
                     lambda a, b: a @ b)
gpu_fp16_vs_cpu_fp32("softmax_fp16",
                     lambda d, t: [torch.randn(16, 64, device=d, dtype=t)],
                     lambda a: F.softmax(a, dim=-1))

# ---------------------------------------------------------- 4. training
section("training loop")
try:
    torch.manual_seed(42)
    mlp = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10)).to(dev)
    opt = torch.optim.SGD(mlp.parameters(), lr=0.05)
    data = torch.randn(256, 64, device=dev)
    tgt = torch.randint(0, 10, (256,), device=dev)
    losses = []
    for _ in range(60):
        opt.zero_grad()
        out = mlp(data)
        loss = F.cross_entropy(out, tgt)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    check("train_loss_decreases", losses[-1] < losses[0] * 0.9,
          f"{losses[0]:.4f} -> {losses[-1]:.4f}")
    check("train_no_nan", all(math.isfinite(x) for x in losses))
    TRAIN_MLP = mlp
except Exception as e:  # noqa: BLE001
    check("training_loop", False, str(e))
    TRAIN_MLP = None

# ------------------------------------------------------- 5. checkpoint
section("checkpoint round-trip")
if TRAIN_MLP is not None:
    try:
        import tempfile
        sd = {k: v_.detach().cpu() for k, v_ in TRAIN_MLP.state_dict().items()}
        with tempfile.TemporaryDirectory() as td:
            p = td + "/ckpt.pt"
            torch.save(sd, p)
            m2 = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10)).to(dev)
            m2.load_state_dict(torch.load(p, map_location="cpu"))
            same = all(torch.equal(sd[k], v_.cpu()) for k, v_ in m2.state_dict().items())
            check("ckpt_bitexact", same)
            # inference determinism GPU==GPU after reload
            x = torch.randn(4, 64, device=dev)
            with torch.no_grad():
                o1 = TRAIN_MLP(x)
                o2 = m2(x)
            check("ckpt_infer_match", torch.allclose(o1, o2, atol=1e-6))
    except Exception as e:  # noqa: BLE001
        check("checkpoint", False, str(e))

# ------------------------------------------------------------- 6. autocast
section("autocast (version-aware)")
try:
    if TRAIN_MLP is not None:
        x = torch.randn(8, 64, device=dev)
        if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
            with torch.amp.autocast("cuda", dtype=torch.float16):
                y = TRAIN_MLP(x)
        elif hasattr(torch.cuda, "amp"):
            with torch.cuda.amp.autocast():
                y = TRAIN_MLP(x)
        else:
            y = None
            print("  (no autocast API — skip)")
        if y is not None:
            check("autocast_fp16_out", y.dtype == torch.float16, str(y.dtype))
except Exception as e:  # noqa: BLE001
    check("autocast", False, str(e))

# ------------------------------------------------------------- summary
print("\n" + "=" * 50)
print(f"TOTAL: {PASS + FAIL}  PASS: {PASS}  FAIL: {FAIL}")
if FAILURES:
    print("FAILED:", ", ".join(FAILURES))
print(f"VERDICT: {'PASS' if FAIL == 0 else 'FAIL'}")
sys.exit(1 if FAIL else 0)
