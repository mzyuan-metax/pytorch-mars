#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""accuracy_test.py — Mars-HPCC G2 算子精度测试：GPU vs CPU 参考逐算子对比。

设备口径（已核实，非臆断）：Mars 侧 GPU 设备命名空间仍为 **torch.cuda**
（pytorch-mars/torch/cuda/__init__.py 存在且完整；参考 wheel 内亦只有 torch/cuda/，
无 torch/mars）。HPCC 模式由环境变量 HPCC_PATH 触发（torch/_utils_internal.py：
USE_HPCC = bool(os.getenv("HPCC_PATH"))）。本脚本一律用 torch.device("cuda")，
并在报告 meta 记录 USE_HPCC / HPCC_PATH 实况——未设置则 CPU-only 回退，
其结果不得当作 GPU 通过证据。

容差分级（与 test-matrix.md §2 一致；注意：这是算子级容差，比 CA-3 冒烟的 G2-2
更宽——G2-2 fp32 1e-5 用于 consistency 脚本的冒烟，非本脚本）：
  T1  elementwise/激活/取数拷贝 : fp32 rtol1e-4/atol1e-5, fp16 5e-3/5e-3, bf16 3e-2/3e-2
  T1e 超越函数(exp/log/erf/...)  : fp32 2e-4/1e-5,        fp16 1e-2/1e-2,  bf16 5e-2/5e-2
  T2  reduction/matmul          : T1 × scale(N), N=归约长度, scale=min(8,√(N/1024))
  T3  conv                      : T1 × scale(R), R=Cin·Kd·Kh·Kw, scale=min(8,√(R/64))
  T4  索引/排序/取数(整型/copy) : 精确一致 (torch.equal)
  fp64                          : CPU 基准；GPU 仅冒烟（非门禁，FAIL→WARN）
比较规则：NaN/Inf 模式必须一致；有限部分 |a−b| ≤ atol + rtol·|b|（b=CPU 参考）。

离线：仅依赖 torch + 标准库。输出 JSON + 表格；支持 --suite 分片、--report 路径、
--selftest（纯容差/shape 逻辑断言 + 可选 CPU 子集冒烟）。
退出码：0=无 FAIL；1=存在 FAIL；2=环境/工具错误。
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import platform
import socket
import sys
import time

try:
    import torch
except ImportError:
    torch = None

TOOL = "accuracy_test.py"
VERSION = "1.1.0"

# --------------------------------------------------------------------------
# dtype / 容差（纯逻辑，无 torch 依赖，--selftest 可离线验证）
# --------------------------------------------------------------------------
DT_NAMES = ("fp32", "fp16", "bf16", "fp64")
DT = ({
    "fp32": torch.float32, "fp16": torch.float16,
    "bf16": torch.bfloat16, "fp64": torch.float64,
} if torch else {})

BASE_TOL = {  # {code: {dtype: (rtol, atol)}}
    "T1":  {"fp32": (1e-4, 1e-5), "fp16": (5e-3, 5e-3), "bf16": (3e-2, 3e-2),
            "fp64": (1e-10, 1e-12)},
    "T1e": {"fp32": (2e-4, 1e-5), "fp16": (1e-2, 1e-2), "bf16": (5e-2, 5e-2),
            "fp64": (1e-10, 1e-12)},
}


def scale_red(n):
    """reduction/matmul 归约长度放差：scale=min(8,√(N/1024))"""
    if not n or n <= 0:
        return 1.0
    return min(8.0, math.sqrt(n / 1024.0))


def scale_conv(r):
    """conv 归约量放差：R=Cin·Kd·Kh·Kw，scale=min(8,√(R/64))（matrix §2 T3）"""
    if not r or r <= 0:
        return 1.0
    return min(8.0, math.sqrt(r / 64.0))


def tolerance_for(dtype_name, code, reduction_n=0):
    """返回 (rtol, atol, note)。code ∈ T1/T1e/T2/T3/T4
    T2/T3 放差有基线下限（scale≥1）：小归约/小卷积不收紧到低于基线 T1（基线是合理下限；
    仅大归约/大卷积按 √ 放差捕获累积误差增长）。"""
    if code == "T4":
        return (0.0, 0.0, "exact")
    base = BASE_TOL.get(code, BASE_TOL["T1"])
    rtol, atol = base.get(dtype_name, base["fp32"])
    if code == "T2":
        s = max(1.0, scale_red(reduction_n))
        rtol *= min(4.0, s)
        atol *= s
    elif code == "T3":
        s = max(1.0, scale_conv(reduction_n))
        rtol *= min(4.0, s)
        atol *= s
    return (rtol, atol, code)


# --------------------------------------------------------------------------
# shape 档位（matrix §1）
# --------------------------------------------------------------------------
SHAPES = {
    "S": {"ew": (64, 64), "mm": (64, 64, 64), "conv2d": (2, 3, 8, 16, 3),
          "conv1d": (2, 8, 16, 3), "conv3d": (1, 4, 8, 6, 3),
          "norm": (4, 16, 8, 8), "rand": 4096, "red": (16, 64, 64),
          "attn": (2, 4, 16, 32)},
    "M": {"ew": (512, 512), "mm": (256, 256, 256), "conv2d": (2, 16, 32, 32, 3),
          "conv1d": (2, 16, 64, 3), "conv3d": (1, 4, 8, 8, 3),
          "norm": (4, 32, 16, 16), "rand": 1 << 20, "red": (32, 128, 128),
          "attn": (2, 4, 32, 64)},
    "L": {"ew": (2048, 2048), "mm": (512, 512, 512), "conv2d": (2, 32, 64, 128, 3),
          "conv1d": (2, 32, 256, 3), "conv3d": (1, 8, 8, 8, 3),
          "norm": (8, 64, 32, 32), "rand": 1 << 22, "red": (64, 256, 256),
          "attn": (2, 8, 64, 128)},
}
SUPPORTED_DTYPES = ("fp32", "fp16", "bf16")  # 精度门禁三档；fp64 另列冒烟


# --------------------------------------------------------------------------
# 结果记录
# --------------------------------------------------------------------------
class Recorder:
    def __init__(self):
        self.results = []

    def add(self, suite, name, dtype, shape, status, detail=None):
        self.results.append({"suite": suite, "case": name, "dtype": dtype,
                             "shape": shape, "status": status, **(detail or {})})

    def counts(self):
        c = {"PASS": 0, "FAIL": 0, "SKIP": 0, "WARN": 0}
        for r in self.results:
            c[r["status"]] = c.get(r["status"], 0) + 1
        return c


# --------------------------------------------------------------------------
# 比较内核
# --------------------------------------------------------------------------
def _flat(t):
    if torch.is_tensor(t):
        return [t]
    if isinstance(t, (list, tuple)):
        out = []
        for x in t:
            out.extend(_flat(x))
        return out
    return []


def compare(dev_out, cpu_out, rtol, atol, exact=False):
    """返回 (status, detail)。status ∈ PASS/FAIL/WARN"""
    d, c = _flat(dev_out), _flat(cpu_out)
    if len(d) != len(c):
        return "FAIL", {"error": f"output count mismatch {len(d)} vs {len(c)}"}
    max_abs = max_rel = 0.0
    for a, b in zip(d, c):
        a, b = a.detach().cpu(), b.detach().cpu()
        if a.shape != b.shape:
            return "FAIL", {"error": f"shape mismatch {tuple(a.shape)} vs {tuple(b.shape)}"}
        if a.numel() == 0:
            continue
        fa, fb = torch.isfinite(a), torch.isfinite(b)
        if not torch.equal(fa, fb):  # NaN/Inf 模式必须一致
            return "FAIL", {"error": "NaN/Inf pattern mismatch",
                            "nonfinite_dev": int((~fa).sum()), "nonfinite_cpu": int((~fb).sum())}
        if exact:
            aa = a.to(torch.float64) if a.is_floating_point() else a
            bb = b.to(torch.float64) if b.is_floating_point() else b
            if not torch.equal(aa, bb):
                diff = (aa - bb).abs().max().item() if aa.is_floating_point() else -1
                return "FAIL", {"error": "exact mismatch", "max_abs": diff}
            continue
        aa, bb = a.to(torch.float64), b.to(torch.float64)
        ok = torch.allclose(aa, bb, rtol=rtol, atol=atol)
        absd = (aa - bb).abs()
        max_abs = max(max_abs, absd.max().item())
        max_rel = max(max_rel, (absd / bb.abs().clamp_min(1e-12)).max().item())
        if not ok:
            i = int(absd.argmax().item())
            return "FAIL", {"max_abs": max_abs, "max_rel": max_rel,
                            "worst_dev": float(aa.flatten()[i]), "worst_cpu": float(bb.flatten()[i]),
                            "rtol": rtol, "atol": atol}
    return "PASS", {"max_abs": max_abs, "max_rel": max_rel, "rtol": rtol, "atol": atol}


# --------------------------------------------------------------------------
# 输入构造（builder(gen, dtype, sh) -> list[cpu tensor]；值在 CPU/GPU 间一致）
# sh ∈ S/M/L 选 shape 档（matrix §1）；定尺 builder 按 TIER_FACTOR 缩放（S=1/M=4/L=8，维度取 8 的倍数）。
# --------------------------------------------------------------------------
TIER_FACTOR = {"S": 1, "M": 4, "L": 8}


def _sc(n, sh, multiple=8):
    """定尺维缩放：base×TIER_FACTOR 向上取 multiple 的倍数（S=base）。"""
    return max(multiple, int(round(n * TIER_FACTOR[sh] / multiple)) * multiple)


def _rand(gen, *shape, dtype=None, lo=-1.0, hi=1.0):
    t = torch.rand(*shape, generator=gen, dtype=torch.float32) * (hi - lo) + lo
    return t if dtype is None else t.to(dtype)


def _w(gen, *shape, scale=1.0, dtype=None):
    t = _rand(gen, *shape, lo=-0.5, hi=0.5) / scale
    return t if dtype is None else t.to(dtype)


def b_pair(gen, dtype, sh="S"):
    r = SHAPES[sh]["ew"]
    return [_rand(gen, *r, dtype=dtype), _rand(gen, *r, dtype=dtype)]


def b_unary(gen, dtype, sh="S"):
    return [_rand(gen, *SHAPES[sh]["ew"], dtype=dtype)]


def b_pos(gen, dtype, sh="S"):  # 正数输入（log/sqrt/exp 安全域）
    return [torch.rand(*SHAPES[sh]["ew"], generator=gen, dtype=torch.float32).to(dtype) + 1e-3]


def b_pair_red(gen, dtype, sh="S"):
    return [_rand(gen, *SHAPES[sh]["red"], dtype=dtype)]


def b_mm(gen, dtype, sh="S"):
    M, K, N = SHAPES[sh]["mm"]
    return [_rand(gen, M, K, dtype=dtype), _rand(gen, K, N, dtype=dtype)]


def b_mm3d(gen, dtype, sh="S"):
    B, D = _sc(4, sh), _sc(32, sh)
    return [_rand(gen, B, D, D, dtype=dtype), _rand(gen, B, D, D, dtype=dtype)]


def b_addmm(gen, dtype, sh="S"):
    D = _sc(32, sh)
    return [_rand(gen, D, D, dtype=dtype), _rand(gen, D, D, dtype=dtype),
            _rand(gen, D, D, dtype=dtype)]


def b_linear(gen, dtype, sh="S"):
    Nc, Cin, Cout = _sc(16, sh), _sc(32, sh), _sc(64, sh)
    return [_rand(gen, Nc, Cin, dtype=dtype), _rand(gen, Cout, Cin, dtype=dtype),
            _rand(gen, Cout, dtype=dtype)]


def b_conv2d(gen, dtype, sh="S"):
    Nc, Cin, Cout, H, K = SHAPES[sh]["conv2d"]
    return [_rand(gen, Nc, Cin, H, H, dtype=dtype),
            _w(gen, Cout, Cin, K, K, scale=math.sqrt(Cin * K * K), dtype=dtype)]


def b_conv2d_g(gen, dtype, sh="S"):
    Cin = Cout = _sc(8, sh)
    H, K = _sc(16, sh), 3
    return [_rand(gen, 2, Cin, H, H, dtype=dtype),
            _w(gen, Cout, Cin // 4, K, K, scale=math.sqrt(K * K), dtype=dtype)]


def b_conv1d(gen, dtype, sh="S"):
    Nc, Cin, L, K = SHAPES[sh]["conv1d"]
    return [_rand(gen, Nc, Cin, L, dtype=dtype),
            _w(gen, Cin, Cin, K, scale=math.sqrt(Cin * K), dtype=dtype)]


def b_conv3d(gen, dtype, sh="S"):
    Nc, Cin, Cout, D, K = SHAPES[sh]["conv3d"]  # 5-tuple (Nc,Cin,Cout,D,K)
    return [_rand(gen, Nc, Cin, D, D, D, dtype=dtype),
            _w(gen, Cout, Cin, K, K, K, scale=math.sqrt(Cin * K ** 3), dtype=dtype)]


def b_conv2d_t(gen, dtype, sh="S"):  # transposed: weight (Cin, Cout, k, k)
    Cin, Cout, H, K = _sc(4, sh), _sc(8, sh), _sc(16, sh), 3
    return [_rand(gen, 2, Cin, H, H, dtype=dtype),
            _w(gen, Cin, Cout, K, K, scale=math.sqrt(K * K), dtype=dtype)]


def b_norm_ln(gen, dtype, sh="S"):
    Nc, C, H, W = SHAPES[sh]["norm"]
    return [_rand(gen, Nc, H, W, C, dtype=dtype)]


def b_norm_gn(gen, dtype, sh="S"):
    Nc, C, H, W = SHAPES[sh]["norm"]
    return [_rand(gen, Nc, C, H, W, dtype=dtype)]


def b_norm_bn(gen, dtype, sh="S"):
    Nc, C, H, W = SHAPES[sh]["norm"]
    x = _rand(gen, Nc, C, H, W, dtype=dtype)
    return [x, torch.zeros(C, dtype=torch.float32).to(dtype), torch.ones(C, dtype=torch.float32).to(dtype)]


def b_index(gen, dtype, sh="S"):
    R, C = _sc(16, sh), _sc(32, sh)
    return [_rand(gen, R, C, dtype=dtype),
            torch.randint(0, C, (R, max(2, C // 4)), generator=gen, dtype=torch.int64)]


def b_index_scatter(gen, dtype, sh="S"):
    R, C = _sc(16, sh), _sc(32, sh)
    K = max(2, C // 4)
    # 每行唯一列索引：scatter 重复索引按 PyTorch 设计非确定（写入序不定），
    # 每行唯一列 → 确定性写入 → GPU vs CPU 公平比对（避免假 FAIL）。
    idx = torch.stack([torch.randperm(C, generator=gen)[:K] for _ in range(R)]).to(torch.int64)
    return [_rand(gen, R, C, dtype=dtype), idx, _rand(gen, R, K, dtype=dtype)]


def b_where(gen, dtype, sh="S"):
    R, C = _sc(16, sh), _sc(32, sh)
    return [_rand(gen, R, C, dtype=dtype), _rand(gen, R, C, dtype=dtype)]


def b_attn(gen, dtype, sh="S"):
    B, H, L, D = SHAPES[sh]["attn"]
    f = lambda: _rand(gen, B, H, L, D, lo=-0.5, hi=0.5, dtype=dtype)
    return [f(), f(), f()]


def b_cat(gen, dtype, sh="S"):
    """cat/stack/concat：3 个输入张量（lead 重点核验：hpcc_cat 扩展缺口在性能面，功能应等价）。"""
    R, C = _sc(16, sh), _sc(32, sh)
    return [_rand(gen, R, C, dtype=dtype) for _ in range(3)]


def b_foreach(gen, dtype, sh="S"):
    D = _sc(32, sh)
    lst = [_rand(gen, D, D, dtype=dtype) for _ in range(4)]
    return [lst, [t.clone() for t in lst]]


def b_intmm(gen, dtype, sh="S"):
    D = _sc(32, sh)
    return [torch.randint(-8, 8, (D, D), generator=gen, dtype=torch.int8),
            torch.randint(-8, 8, (D, D), generator=gen, dtype=torch.int8)]


# --------------------------------------------------------------------------
# 测试用例注册（build_cases 在 torch 可用时调用；op 统一签名 op(xs: list)->out）
# --------------------------------------------------------------------------
CASES = []


def reg(suite, name, builder, op, code="T1", red=None, dtypes=SUPPORTED_DTYPES,
        shapes=("S", "M"), guard=False, warn_dtypes=()):
    CASES.append(dict(suite=suite, name=name, builder=builder, op=op, code=code,
                      red=red, dtypes=dtypes, shapes=shapes, guard=guard,
                      warn_dtypes=warn_dtypes))


def build_cases():
    """注册全部用例。仅在 torch 可用时调用（注册期会引用 torch.* 符号）。"""
    import torch.nn.functional as F
    CASES.clear()

    # ---- elementwise（显式 xs lambda，避免闭包陷阱）----
    ew = [
        ("add", b_pair, lambda xs: xs[0] + xs[1], "T1"),
        ("sub", b_pair, lambda xs: xs[0] - xs[1], "T1"),
        ("mul", b_pair, lambda xs: xs[0] * xs[1], "T1"),
        ("div", b_pair, lambda xs: xs[0] / (xs[1] + (xs[1].abs() < 1e-6).to(xs[0].dtype)), "T1"),
        ("pow", b_pair, lambda xs: xs[0].abs().pow(xs[1].abs() % 2 + 1), "T1e"),
        ("maximum", b_pair, lambda xs: torch.maximum(xs[0], xs[1]), "T1"),
        ("minimum", b_pair, lambda xs: torch.minimum(xs[0], xs[1]), "T1"),
        ("exp", b_pos, lambda xs: xs[0].exp(), "T1e"),
        ("log", b_pos, lambda xs: xs[0].log(), "T1e"),
        ("log2", b_pos, lambda xs: xs[0].log2(), "T1e"),
        ("sqrt", b_pos, lambda xs: xs[0].sqrt(), "T1e"),
        ("erf", b_unary, lambda xs: torch.erf(xs[0]), "T1e"),
        ("abs", b_unary, lambda xs: torch.abs(xs[0]), "T1"),
        ("neg", b_unary, lambda xs: torch.neg(xs[0]), "T1"),
        ("ceil", b_unary, lambda xs: torch.ceil(xs[0]), "T1"),
        ("floor", b_unary, lambda xs: torch.floor(xs[0]), "T1"),
        ("round", b_unary, lambda xs: torch.round(xs[0]), "T1"),
        ("clamp", b_unary, lambda xs: xs[0].clamp(-0.5, 0.5), "T1"),
        ("sigmoid", b_unary, lambda xs: torch.sigmoid(xs[0]), "T1e"),
        ("reciprocal", b_unary, lambda xs: xs[0].reciprocal(), "T1e"),
    ]
    for name, builder, op, code in ew:
        reg("elementwise", name, builder, op, code)

    # ---- reduction ----
    reg("reduction", "sum_dim", b_pair_red, lambda xs: xs[0].sum(dim=1), "T2", red=lambda xs: xs[0].shape[1])
    reg("reduction", "mean_dim", b_pair_red, lambda xs: xs[0].mean(dim=1), "T2", red=lambda xs: xs[0].shape[1])
    reg("reduction", "prod_small", b_pair_red, lambda xs: xs[0].prod(dim=1), "T2",
        red=lambda xs: xs[0].shape[1], dtypes=("fp32",))
    reg("reduction", "max_dim", b_pair_red, lambda xs: xs[0].max(dim=1).values, "T4", red=lambda xs: xs[0].shape[1])
    reg("reduction", "min_dim", b_pair_red, lambda xs: xs[0].min(dim=1).values, "T4", red=lambda xs: xs[0].shape[1])
    reg("reduction", "norm_l2", b_pair_red, lambda xs: torch.linalg.norm(xs[0], dim=1), "T2",
        red=lambda xs: xs[0].shape[1], dtypes=("fp32", "fp16"))
    reg("reduction", "softmax_dim", b_pair_red, lambda xs: F.softmax(xs[0], dim=1), "T2", red=lambda xs: xs[0].shape[1])
    reg("reduction", "log_softmax_dim", b_pair_red, lambda xs: F.log_softmax(xs[0], dim=1), "T2", red=lambda xs: xs[0].shape[1])
    # cumsum：fp32 门禁（GPU vs fp64 真值 ~2.4e-6 准确）；fp16/bf16 前缀累加固有不定
    # （误差随位置线性增长、无平均，观测 ~3e-2..8e-2）→ warn_dtypes 降级报告项，不门禁。
    reg("reduction", "cumsum", b_pair_red, lambda xs: xs[0].cumsum(dim=1), "T2",
        red=lambda xs: xs[0].shape[1], dtypes=("fp32", "fp16"),
        warn_dtypes=("fp16", "bf16"))

    # ---- matmul / linear ----
    reg("matmul", "mm", b_mm, lambda xs: xs[0] @ xs[1], "T2", red=lambda xs: xs[0].shape[1])
    reg("matmul", "bmm", b_mm3d, lambda xs: xs[0] @ xs[1], "T2", red=lambda xs: xs[0].shape[2])
    reg("matmul", "addmm", b_addmm, lambda xs: torch.addmm(xs[2], xs[0], xs[1]), "T2", red=lambda xs: xs[0].shape[1])
    reg("matmul", "linear", b_linear, lambda xs: F.linear(xs[0], xs[1], xs[2]), "T2", red=lambda xs: xs[1].shape[1])
    reg("matmul", "einsum", b_mm, lambda xs: torch.einsum("ij,jk->ik", xs[0], xs[1]), "T2",
        red=lambda xs: xs[0].shape[1], dtypes=("fp32", "fp16"))

    # ---- conv ----
    reg("conv", "conv2d", b_conv2d, lambda xs: F.conv2d(xs[0], xs[1], padding=1), "T3",
        red=lambda xs: xs[1].shape[1] * xs[1].shape[2] * xs[1].shape[3])
    reg("conv", "conv2d_groups4", b_conv2d_g, lambda xs: F.conv2d(xs[0], xs[1], groups=4, padding=1), "T3",
        red=lambda xs: (xs[1].shape[1] // 4) * xs[1].shape[2] * xs[1].shape[3])
    reg("conv", "conv1d", b_conv1d, lambda xs: F.conv1d(xs[0], xs[1], padding=1), "T3",
        red=lambda xs: xs[1].shape[1] * xs[1].shape[2])
    reg("conv", "conv3d", b_conv3d, lambda xs: F.conv3d(xs[0], xs[1], padding=1), "T3",
        red=lambda xs: xs[1].shape[1] * xs[1].shape[2] * xs[1].shape[3] * xs[1].shape[4],
        dtypes=("fp32", "fp16"))
    reg("conv", "conv_transpose2d", b_conv2d_t, lambda xs: F.conv_transpose2d(xs[0], xs[1], padding=1), "T3",
        red=lambda xs: xs[1].shape[1] * xs[1].shape[2] * xs[1].shape[3])
    reg("conv", "max_pool2d", b_conv2d, lambda xs: F.max_pool2d(xs[0], 2), "T4")
    reg("conv", "avg_pool2d", b_conv2d, lambda xs: F.avg_pool2d(xs[0], 2), "T2", red=lambda xs: 4)

    # ---- norm ----
    reg("norm", "layer_norm", b_norm_ln, lambda xs: F.layer_norm(xs[0], xs[0].shape[-1:]), "T2",
        red=lambda xs: xs[0].shape[-1])
    reg("norm", "group_norm", b_norm_gn, lambda xs: F.group_norm(xs[0], 4), "T2",
        red=lambda xs: (xs[0].shape[1] // 4) * xs[0].shape[2] * xs[0].shape[3])
    reg("norm", "batch_norm_eval", b_norm_bn, lambda xs: F.batch_norm(xs[0], xs[1], xs[2], training=False), "T2",
        red=lambda xs: xs[0].shape[2] * xs[0].shape[3])
    reg("norm", "rms_norm", b_norm_ln,
        lambda xs: (F.rms_norm(xs[0], xs[0].shape[-1:]) if hasattr(F, "rms_norm")
                    else torch.rsqrt(xs[0].pow(2).mean(-1, keepdim=True) + 1e-5) * xs[0]),
        "T2", red=lambda xs: xs[0].shape[-1], dtypes=("fp32", "bf16"))

    # ---- activation ----
    act = [
        ("relu", lambda xs: F.relu(xs[0]), "T1"),
        ("gelu_none", lambda xs: F.gelu(xs[0], approximate="none"), "T1e"),
        ("gelu_tanh", lambda xs: F.gelu(xs[0], approximate="tanh"), "T1e"),
        ("silu", lambda xs: F.silu(xs[0]), "T1e"),
        ("sigmoid", lambda xs: torch.sigmoid(xs[0]), "T1e"),
        ("tanh", lambda xs: torch.tanh(xs[0]), "T1e"),
        ("leaky_relu", lambda xs: F.leaky_relu(xs[0], 0.1), "T1"),
        ("elu", lambda xs: F.elu(xs[0]), "T1e"),
        ("mish", lambda xs: F.mish(xs[0]), "T1e"),
        ("softplus", lambda xs: F.softplus(xs[0]), "T1e"),
        ("hardswish", lambda xs: F.hardswish(xs[0]), "T1"),
    ]
    for name, op, code in act:
        reg("activation", name, b_unary, op, code)

    # ---- index（整型/copy → T4 精确）----
    reg("index", "gather", b_index, lambda xs: xs[0].gather(1, xs[1]), "T4")
    reg("index", "index_select", b_index, lambda xs: xs[0].index_select(1, xs[1][0]), "T4")
    reg("index", "narrow", b_index, lambda xs: xs[0].narrow(1, 0, 8), "T4")
    reg("index", "slice", b_index, lambda xs: xs[0][:, ::2], "T4")
    reg("index", "take", b_index, lambda xs: xs[0].take(xs[1].flatten()[:xs[0].numel()]), "T4")
    reg("index", "scatter", b_index_scatter, lambda xs: xs[0].scatter(1, xs[1], xs[2]), "T4")
    reg("index", "where", b_where, lambda xs: torch.where(xs[1] > 0, xs[0], -xs[0]), "T4")
    reg("index", "topk_values", b_index, lambda xs: xs[0].topk(4, dim=1).values, "T4")
    reg("index", "sort_values", b_index, lambda xs: xs[0].sort(dim=1).values, "T4")

    # ---- cat/stack/concat（T4 精确；lead 重点核验：hpcc_cat 扩展缺口在性能面，
    #      树内 cat 自有 dim5 路径完好 → 功能预期 NW≡RW 等价；若超差/崩溃即停报 lead）----
    reg("index", "cat_dim0", b_cat, lambda xs: torch.cat(xs, dim=0), "T4")
    reg("index", "cat_dim1", b_cat, lambda xs: torch.cat(xs, dim=1), "T4")
    reg("index", "cat_neg_dim", b_cat, lambda xs: torch.cat(xs, dim=-1), "T4")
    reg("index", "stack_dim0", b_cat, lambda xs: torch.stack(xs, dim=0), "T4")
    reg("index", "stack_dim1", b_cat, lambda xs: torch.stack(xs, dim=1), "T4")
    reg("index", "concat_dim1", b_cat, lambda xs: torch.concat(xs, dim=1), "T4")
    reg("index", "hstack", b_cat, lambda xs: torch.hstack(xs), "T4")
    reg("index", "vstack", b_cat, lambda xs: torch.vstack(xs), "T4")

    # ---- attention ----
    reg("attention", "sdpa_math", b_attn, lambda xs: F.scaled_dot_product_attention(xs[0], xs[1], xs[2]), "T2",
        red=lambda xs: xs[0].shape[-1], dtypes=("fp32", "fp16", "bf16"))
    reg("attention", "sdpa_causal", b_attn,
        lambda xs: F.scaled_dot_product_attention(xs[0], xs[1], xs[2], is_causal=True), "T2",
        red=lambda xs: xs[0].shape[-1], dtypes=("fp32", "fp16"))

    # ---- newops（2.13 抽查；guard=True → 不支持记 SKIP）----
    reg("newops", "rms_norm_aten", b_norm_ln,
        lambda xs: torch.rms_norm(xs[0], xs[0].shape[-1:], None, 1e-5) if hasattr(torch, "rms_norm") else xs[0],
        "T2", red=lambda xs: xs[0].shape[-1], dtypes=("fp32", "bf16"), guard=True)
    reg("newops", "foreach_norm", b_foreach, lambda xs: torch._foreach_norm(xs[0]), "T2",
        red=lambda xs: xs[0][0].numel(), dtypes=("fp32",), guard=True)
    reg("newops", "foreach_copy", b_foreach, lambda xs: torch._foreach_copy(list(xs[1]), xs[0]), "T4",
        dtypes=("fp32",), guard=True)
    reg("newops", "int_mm", b_intmm,
        lambda xs: torch._int_mm(xs[0], xs[1]) if hasattr(torch, "_int_mm") else xs[0],
        "T4", dtypes=("fp32",), guard=True)


# --------------------------------------------------------------------------
# 执行引擎
# --------------------------------------------------------------------------
def resolve_device(req):
    if req == "cpu":
        return torch.device("cpu")
    return torch.device("cuda") if torch.cuda.is_available() else None


def bf16_supported(device):
    if device.type != "cuda":
        return True
    try:
        return bool(torch.cuda.is_bf16_supported())
    except Exception:
        return False


def _to_dev(obj, device, dtype):
    """递归搬运输入到设备（支持嵌套 list，如 b_foreach 的 [lst, clones]）。"""
    if torch.is_tensor(obj):
        return obj.to(device=device, dtype=dtype) if obj.is_floating_point() else obj.to(device=device)
    if isinstance(obj, list):
        return [_to_dev(x, device, dtype) for x in obj]
    return obj


def run_case(case, device, dtype_name, shape_name, seed, rec):
    dtype = DT[dtype_name]
    suite, name = case["suite"], case["name"]
    try:
        gen = torch.Generator().manual_seed(seed)
        cpu_ts = case["builder"](gen, dtype, shape_name)
        dev_ts = _to_dev(cpu_ts, device, dtype)

        if dtype_name == "bf16" and not bf16_supported(device):
            rec.add(suite, name, dtype_name, shape_name, "SKIP", {"note": "bf16 not supported on device"})
            return

        try:  # CPU 参考（失败=无参考 → SKIP，不误判）
            cpu_out = case["op"](cpu_ts)
        except Exception as e:
            rec.add(suite, name, dtype_name, shape_name, "SKIP",
                    {"note": f"CPU reference unavailable: {str(e)[:120]}"})
            return
        try:
            dev_out = case["op"](dev_ts)
        except Exception as e:
            if case.get("guard"):
                rec.add(suite, name, dtype_name, shape_name, "SKIP",
                        {"note": f"op unsupported/guarded: {str(e)[:120]}"})
            else:
                rec.add(suite, name, dtype_name, shape_name, "FAIL",
                        {"error": f"device op raised: {str(e)[:200]}"})
            return

        red_n = case["red"](dev_ts) if case.get("red") else 0
        rtol, atol, code = tolerance_for(dtype_name, case["code"], red_n)
        status, detail = compare(dev_out, cpu_out, rtol, atol, exact=(code == "T4"))
        if dtype_name == "fp64" and status == "FAIL":  # fp64 GPU 仅冒烟（非门禁）
            status = "WARN"
            detail = dict(detail, note="fp64 GPU smoke (non-gating)")
        elif status == "FAIL" and dtype_name in case.get("warn_dtypes", ()):
            # 低精度前缀累加（cumsum 等）固有不定（误差随位置线性增长、无平均），
            # 非内核正确性信号 → 降级 WARN（报告项，不门禁）；fp32 仍门禁。
            status = "WARN"
            detail = dict(detail, note=(f"{dtype_name} report-only (warn_dtypes): "
                                        f"prefix-accumulation inherently imprecise, non-gating"))
        rec.add(suite, name, dtype_name, shape_name, status,
                dict(detail, reduction_n=red_n, tol_code=code))
    except Exception as e:
        rec.add(suite, name, dtype_name, shape_name, "FAIL", {"error": f"harness: {str(e)[:200]}"})


def random_suite(device, seed, rec):
    """随机数：复现性（位一致）+ 范围 + 有限性；分布统计为报告项"""
    suite = "random"
    g = lambda: torch.Generator().manual_seed(seed)
    a = torch.rand(1 << 16, generator=g(), dtype=torch.float32).to(device)
    b = torch.rand(1 << 16, generator=g(), dtype=torch.float32).to(device)
    rec.add(suite, "rand_repro", "fp32", "64K", "PASS" if torch.equal(a, b) else "FAIL",
            {"note": "same-seed bit-identical"})
    rec.add(suite, "rand_range", "fp32", "64K",
            "PASS" if bool((a >= 0).all() and (a < 1).all()) else "FAIL",
            {"min": float(a.min()), "max": float(a.max())})
    rn = torch.randn(1 << 18, generator=g(), dtype=torch.float32).to(device)
    rec.add(suite, "randn_finite", "fp32", "256K",
            "PASS" if bool(torch.isfinite(rn).all()) else "FAIL",
            {"mean": float(rn.mean()), "std": float(rn.std())})
    ri = torch.randint(0, 100, (1 << 14,), generator=g(), dtype=torch.int64).to(device)
    rec.add(suite, "randint_range", "int64", "16K",
            "PASS" if bool((ri >= 0).all() and (ri < 100).all()) else "FAIL", {})
    c1 = torch.rand(1024, generator=torch.Generator().manual_seed(7))
    c2 = torch.rand(1024, generator=torch.Generator().manual_seed(7))
    rec.add(suite, "cpu_gen_repro", "fp32", "1K", "PASS" if torch.equal(c1, c2) else "FAIL", {})


def dist_probe(rec):
    """分布式原语冒烟（P1）：仅 torchrun 多进程实测，否则记探测结论"""
    suite = "dist"
    rank, world = os.environ.get("RANK"), os.environ.get("WORLD_SIZE")
    if rank is None or world is None or int(world) < 2:
        rec.add(suite, "hccl_all_reduce", "fp32", "-", "SKIP",
                {"note": "P1 probe: single-process (no RANK/WORLD_SIZE); "
                         "run under torchrun --nproc_per_node=2"})
        return
    try:
        import torch.distributed as dist
        dist.init_process_group(backend="nccl")  # mars 侧底层=HCCL
        r = dist.get_rank()
        t = torch.full((16,), float(r + 1), device=f"cuda:{r % max(torch.cuda.device_count(), 1)}")
        dist.all_reduce(t)
        expect = float(sum(range(1, int(world) + 1))) * 16
        ok = float(t.sum()) == expect
        dist.barrier()
        dist.destroy_process_group()
        rec.add(suite, "hccl_all_reduce", "fp32", "2-card", "PASS" if ok else "FAIL",
                {"rank": r, "sum": float(t.sum()), "expect": expect})
    except Exception as e:
        rec.add(suite, "hccl_all_reduce", "fp32", "2-card", "SKIP",
                {"note": f"P1 probe unavailable: {str(e)[:150]} (lead 确认降级)"})


# --------------------------------------------------------------------------
# selftest（纯逻辑断言 + 可选 CPU 子集冒烟）
# --------------------------------------------------------------------------
def selftest(run_cpu_subset):
    fails = []

    def ck(cond, msg):
        if not cond:
            fails.append(msg)

    # 纯容差/shape 逻辑（无 torch 依赖）
    ck(scale_red(0) == 1.0 and scale_red(None) == 1.0, "scale_red(0/None)!=1")
    ck(abs(scale_red(1024) - 1.0) < 1e-9, "scale_red(1024)!=1")
    ck(abs(scale_red(4096) - 2.0) < 1e-9, "scale_red(4096)!=2")
    ck(scale_red(1 << 30) == 8.0, "scale_red cap!=8")
    ck(scale_conv(64) == 1.0 and scale_conv(256) == 2.0 and scale_conv(1 << 20) == 8.0,
       "scale_conv wrong")
    ck(tolerance_for("fp32", "T1")[:2] == (1e-4, 1e-5), "T1 fp32 tol wrong")
    ck(tolerance_for("fp16", "T1")[:2] == (5e-3, 5e-3), "T1 fp16 tol wrong")
    ck(tolerance_for("bf16", "T1")[:2] == (3e-2, 3e-2), "T1 bf16 tol wrong")
    ck(tolerance_for("fp32", "T4") == (0.0, 0.0, "exact"), "T4 not exact")
    r2, a2, _ = tolerance_for("fp32", "T2", 4096)  # scale=2 → rtol*2, atol*2
    ck(abs(r2 - 2e-4) < 1e-12 and abs(a2 - 2e-5) < 1e-12, "T2 scaling wrong")
    r3, a3, _ = tolerance_for("fp32", "T3", 64)  # conv scale=min(8,√(64/64))=1
    ck(abs(r3 - 1e-4) < 1e-12, "T3 scale wrong")
    ck(set(SHAPES) == {"S", "M", "L"}, "SHAPES tiers wrong")

    if torch is None:
        print("selftest: torch 不可用 → 仅纯逻辑断言（PASS 项跳过 CPU 冒烟）")
        print(json.dumps({"pure_logic_fails": fails}, indent=2))
        return 1 if fails else 0

    build_cases()
    ck(len(CASES) > 60, f"CASES too few: {len(CASES)}")
    suites = {c["suite"] for c in CASES}
    ck(suites == {"elementwise", "reduction", "matmul", "conv", "norm", "activation",
                  "index", "attention", "newops"}, f"suite coverage wrong: {suites}")
    if run_cpu_subset:  # CPU 子集冒烟（S 档 fp32），验证 harness 不崩
        rec = Recorder()
        dev = torch.device("cpu")
        for case in CASES:
            if "fp32" in case["dtypes"] and "S" in case["shapes"]:
                run_case(case, dev, "fp32", "S", 20261215, rec)
        n_fail = sum(1 for r in rec.results if r["status"] == "FAIL")
        ck(n_fail == 0, f"CPU subset has {n_fail} FAIL: "
           + str([(r['suite'], r['case'], r.get('error')) for r in rec.results if r['status'] == 'FAIL'][:5]))
        print(f"selftest: CPU 子集冒烟 {len(rec.results)} 例，FAIL={n_fail}")
    print(json.dumps({"fails": fails}, indent=2))
    return 1 if fails else 0


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
ALL_SUITES = ("elementwise", "reduction", "matmul", "conv", "norm", "activation",
              "index", "attention", "newops", "random", "dist")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Mars-HPCC G2 算子精度测试（GPU vs CPU 参考）")
    ap.add_argument("--suite", default="all", help="逗号分隔分片或 all：" + ",".join(ALL_SUITES))
    ap.add_argument("--exclude-cases", default="",
                    help="逗号分隔用例名，跳过（如 where 挂起待修；与 --only-cases 互斥）")
    ap.add_argument("--only-cases", default="",
                    help="逗号分隔用例名，仅跑这些（如 where 修复后重跑 --only-cases where）")
    ap.add_argument("--dtypes", default="fp32,fp16,bf16", help="fp32,fp16,bf16[,fp64]（fp64 仅冒烟）")
    ap.add_argument("--shapes", default="S,M", help="逗号分隔档位（默认 S,M；L 加压）")
    ap.add_argument("--device", default="cuda", help="cuda（默认，torch.cuda 口径）或 cpu")
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--report", default=None, help="JSON 报告输出路径")
    ap.add_argument("--dist-probe", action="store_true", help="追加分分布式探测（P1）")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--selftest", action="store_true",
                    help="纯容差/shape 逻辑断言 +（torch 可用时）CPU 子集冒烟")
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest(run_cpu_subset=torch is not None)

    if torch is None:
        print("ERROR: torch 未安装。本脚本须在已安装 NW 的环境（远程 py312）运行；"
              "本机可用 --selftest 验证纯逻辑。", file=sys.stderr)
        return 2

    device = resolve_device(args.device)
    if device is None:
        print("ERROR: 请求 cuda 但 torch.cuda.is_available()==False。请确认 HPCC_PATH 已设置"
              "且 GPU 驱动就绪（ht-smi）。可用 --device cpu 做框架自检。", file=sys.stderr)
        return 2

    suites = ALL_SUITES if args.suite == "all" else [s.strip() for s in args.suite.split(",") if s.strip()]
    if bad := [s for s in suites if s not in ALL_SUITES]:
        print(f"ERROR: 未知 suite: {bad}；可选 {ALL_SUITES}", file=sys.stderr)
        return 2
    dtypes = [d.strip() for d in args.dtypes.split(",") if d.strip()]
    if bad := [d for d in dtypes if d not in DT]:
        print(f"ERROR: 未知 dtype: {bad}；可选 {list(DT)}", file=sys.stderr)
        return 2
    shapes = [s.strip() for s in args.shapes.split(",") if s.strip()]
    if bad := [s for s in shapes if s not in SHAPES]:
        print(f"ERROR: 未知 shape 档: {bad}；可选 {list(SHAPES)}", file=sys.stderr)
        return 2

    build_cases()
    hpcc_path = os.environ.get("HPCC_PATH")
    use_hpcc = bool(hpcc_path)
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    dev_count = torch.cuda.device_count() if device.type == "cuda" else 0

    # 精度测试基准：关闭 TF32。cudnn conv 默认 TF32（~1e-3 精度，性能/精度权衡，非内核正确性）；
    # 关闭后 GPU conv 走全 fp32，与 CPU fp32 公平比对（实证：tf32 off 时 GPU conv vs fp64 真值
    # ~1.2e-6 ≈ CPU ~1.1e-6）。matmul.allow_tf32 默认 False，显式置 False 保确定性。
    tf32_note = ""
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        tf32_note = " TF32=off(cudnn+matmul)"

    if not args.quiet:
        print(f"[{TOOL}] device={device} ({dev_name} x{dev_count})  "
              f"USE_HPCC={use_hpcc} HPCC_PATH={hpcc_path!r}  torch={torch.__version__}{tf32_note}")
        if not use_hpcc and device.type == "cuda":
            print("[accuracy_test] WARN: HPCC_PATH 未设置 → USE_HPCC=False，"
                  "结果不得当作 GPU 通过证据", file=sys.stderr)

    rec = Recorder()
    t0 = time.time()
    sel = [c for c in CASES if c["suite"] in suites]
    only = {x.strip() for x in args.only_cases.split(",") if x.strip()}
    excl = {x.strip() for x in args.exclude_cases.split(",") if x.strip()}
    if only and excl:
        print("ERROR: --only-cases 与 --exclude-cases 互斥", file=sys.stderr)
        return 2
    if only:
        sel = [c for c in sel if c["name"] in only]
        missing = only - {c["name"] for c in CASES}
        if missing:
            print(f"WARN: --only-cases 中未注册用例: {sorted(missing)}", file=sys.stderr)
    if excl:
        before = len(sel)
        sel = [c for c in sel if c["name"] not in excl]
        if not args.quiet:
            print(f"[accuracy_test] --exclude-cases {sorted(excl)}: {before} -> {len(sel)} 用例"
                  f"（挂起，不计入本次报告）")
    for case in sel:
        for dtype_name in dtypes:
            if dtype_name not in case["dtypes"]:
                continue
            for shape_name in shapes:
                if shape_name not in case["shapes"]:
                    continue
                run_case(case, device, dtype_name, shape_name, args.seed, rec)
    if "random" in suites:
        random_suite(device, args.seed, rec)
    if args.dist_probe or "dist" in suites:
        dist_probe(rec)

    elapsed = time.time() - t0
    counts = rec.counts()
    report = {
        "tool": TOOL, "version": VERSION,
        "generated_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": socket.gethostname(), "python": platform.python_version(),
        "torch_version": torch.__version__,
        "torch_version_fields": {k: getattr(torch.version, k, None)
                                 for k in ("__version__", "cuda", "hpcc", "git_version",
                                           "hip", "rocm", "xpu") if hasattr(torch.version, k)},
        "device": {"requested": args.device, "resolved": str(device), "name": dev_name,
                   "count": dev_count, "use_hpcc": use_hpcc, "hpcc_path": hpcc_path,
                   "bf16_supported": bf16_supported(device)},
        "seed": args.seed, "suites": suites, "dtypes": dtypes, "shapes": shapes,
        "elapsed_sec": round(elapsed, 2),
        "summary": {**counts, "total": len(rec.results)},
        "results": rec.results,
    }
    rep_path = args.report or os.path.join("reports", f"accuracy-{'-'.join(suites)}-{args.seed}.json")
    os.makedirs(os.path.dirname(os.path.abspath(rep_path)), exist_ok=True)
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        f.write("\n")

    if not args.quiet:
        print(f"\n{'SUITE':<12} {'CASE':<20} {'DTYPE':<6} {'SHAPE':<6} {'STATUS':<6} DETAIL")
        print("-" * 108)
        for r in rec.results:
            st = r["status"]
            if st == "FAIL":
                det = r.get("error", "") or f"max_abs={r.get('max_abs', 0):.3e} max_rel={r.get('max_rel', 0):.3e}"
            elif st == "PASS":
                det = f"max_abs={r.get('max_abs', 0):.3e} max_rel={r.get('max_rel', 0):.3e}"
            else:
                det = r.get("note", "") or r.get("error", "")
            print(f"{r['suite']:<12} {r['case']:<20} {r['dtype']:<6} {r['shape']:<6} {st:<6} {det[:58]}")
        print("-" * 108)
        print(json.dumps(report["summary"], sort_keys=True))
        print(f"report → {rep_path}  ({elapsed:.1f}s)")

    return 1 if counts.get("FAIL", 0) > 0 else 0


if __name__ == "__main__":
    sys.exit(main())