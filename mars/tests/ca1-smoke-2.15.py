#!/usr/bin/env python3
"""CA-1 smoke extras for torch 2.15.0+mars: special.i0/i1/i1e dtype behavior.

Context: UnarySpecialOpsKernel.ci i1/i1e dispatch narrowed to
AT_DISPATCH_FLOATING_TYPES under USE_HPCC (upstream latent defect ACL-12239:
chebyshev coefficients are float/double only; with jiterator off,
Half/BFloat16 instantiation fails). Expected: float/double OK;
Half/BFloat16 raise a clean RuntimeError ("not implemented"), never crash.
i0 is expected to work across all dtypes.
"""
import sys
import torch

FAILS = []

def check(name, fn):
    try:
        fn()
        print(f"  PASS {name}")
    except Exception as e:
        print(f"  FAIL {name}: {type(e).__name__}: {str(e)[:120]}")
        FAILS.append(name)

def clean_error(fn, what):
    """fn must raise RuntimeError with a clean message, never crash/segfault."""
    try:
        fn()
    except RuntimeError as e:
        msg = str(e).lower()
        assert "not implemented" in msg or "could not run" in msg or "opaque" in msg, \
            f"{what}: unexpected error message: {str(e)[:120]}"
        return
    raise AssertionError(f"{what}: expected clean RuntimeError, got success")

# --- i1 / i1e: float & double OK ---
def i1_f32():
    y = torch.special.i1(torch.tensor([0.5, 1.0, 2.0, 5.0]))
    assert torch.isfinite(y).all(), y
def i1_f64():
    y = torch.special.i1(torch.tensor([0.5, 1.0], dtype=torch.float64))
    assert torch.isfinite(y).all(), y
def i1e_f32():
    y = torch.special.i1e(torch.tensor([0.5, 1.0, 2.0, 5.0]))
    assert torch.isfinite(y).all(), y
def i1e_f64():
    y = torch.special.i1e(torch.tensor([0.5, 1.0], dtype=torch.float64))
    assert torch.isfinite(y).all(), y

# --- i1 / i1e: Half / BFloat16 clean error on CUDA (ACL-12239 handling) ---
# NOTE: CPU kernels support Half/BFloat16 natively; the narrowed
# AT_DISPATCH_FLOATING_TYPES under USE_HPCC applies to the CUDA path only.
def i1_half():
    clean_error(lambda: torch.special.i1(torch.tensor([1.0], dtype=torch.float16).cuda()), "i1 Half CUDA")
def i1_bf16():
    clean_error(lambda: torch.special.i1(torch.tensor([1.0], dtype=torch.bfloat16).cuda()), "i1 BFloat16 CUDA")
def i1e_half():
    clean_error(lambda: torch.special.i1e(torch.tensor([1.0], dtype=torch.float16).cuda()), "i1e Half CUDA")
def i1e_bf16():
    clean_error(lambda: torch.special.i1e(torch.tensor([1.0], dtype=torch.bfloat16).cuda()), "i1e BFloat16 CUDA")

# --- i0: all dtypes ---
def i0_f32():
    y = torch.special.i0(torch.tensor([0.5, 1.0, 3.0]))
    assert torch.isfinite(y).all(), y
def i0_f64():
    y = torch.special.i0(torch.tensor([0.5, 1.0], dtype=torch.float64))
    assert torch.isfinite(y).all(), y
def i0_half():
    y = torch.special.i0(torch.tensor([0.5, 1.0], dtype=torch.float16))
    assert torch.isfinite(y).all(), y
def i0_bf16():
    y = torch.special.i0(torch.tensor([0.5, 1.0], dtype=torch.bfloat16))
    assert torch.isfinite(y).all(), y

# --- i0 GPU vs CPU bit-comparable (fp32) ---
def i0_gpu_cpu():
    x = torch.tensor([0.25, 0.5, 1.0, 2.0, 4.0])
    g = torch.special.i0(x.cuda()).cpu()
    c = torch.special.i0(x)
    assert torch.allclose(g, c, rtol=1e-5, atol=1e-6), (g, c)

# --- i1 GPU vs CPU (fp32) ---
def i1_gpu_cpu():
    x = torch.tensor([0.25, 0.5, 1.0, 2.0])
    g = torch.special.i1(x.cuda()).cpu()
    c = torch.special.i1(x)
    assert torch.allclose(g, c, rtol=1e-5, atol=1e-6), (g, c)

print("=== CA-1 smoke extras: special.i0/i1/i1e dtype behavior (torch 2.15.0+mars) ===")
check("i1_f32", i1_f32)
check("i1_f64", i1_f64)
check("i1e_f32", i1e_f32)
check("i1e_f64", i1e_f64)
check("i1_half_clean_error", i1_half)
check("i1_bf16_clean_error", i1_bf16)
check("i1e_half_clean_error", i1e_half)
check("i1e_bf16_clean_error", i1e_bf16)
check("i0_f32", i0_f32)
check("i0_f64", i0_f64)
check("i0_half", i0_half)
check("i0_bf16", i0_bf16)
check("i0_gpu_cpu_fp32", i0_gpu_cpu)
check("i1_gpu_cpu_fp32", i1_gpu_cpu)

print("=" * 50)
print(f"TOTAL: {14}  PASS: {14 - len(FAILS)}  FAIL: {len(FAILS)}")
if FAILS:
    print("FAILED:", FAILS)
    sys.exit(1)
print("VERDICT: PASS")
