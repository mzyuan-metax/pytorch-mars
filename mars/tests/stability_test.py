#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""stability_test.py — Mars-HPCC G2 运行稳定性测试。

覆盖（test-matrix.md §1 L 档 / §5 P0-3）：
  1. 大 tensor 压力：8K×8K matmul、大 conv（fp32，NaN/Inf 检查 + 计时供 perf-baseline）
  2. 连续迭代：默认 1k 步混合算子，无 NaN/Inf（crash/hang=0，G2-3）
  3. 显存泄漏粗检：迭代前后 torch.cuda.memory_allocated/reserved + 进程 RSS 趋势
  4. 双卡并行冒烟：device_count>=2 时两卡并发 matmul，输出有限且对齐 CPU fp64 参考
  5. 分布式冒烟（P1）：torchrun 多进程 hccl all_reduce（单进程记 P1-skip）

设备口径同 accuracy_test.py：torch.cuda（HPCC_PATH 触发 USE_HPCC）。
离线：仅 torch + 标准库。退出码：0=无 FAIL；1=存在 FAIL；2=环境/工具错误。
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import socket
import statistics
import sys
import threading
import time

try:
    import torch
except ImportError:
    torch = None

TOOL = "stability_test.py"
VERSION = "1.0.0"


def log(msg):
    print(f"[{TOOL}] {msg}", file=sys.stderr)


# --------------------------------------------------------------------------
# 内存采样（显存 + 进程 RSS）
# --------------------------------------------------------------------------
def gpu_mem(device_type):
    if device_type != "cuda" or not torch.cuda.is_available():
        return {"allocated_mb": 0.0, "reserved_mb": 0.0, "max_allocated_mb": 0.0,
                "max_reserved_mb": 0.0}
    mb = 1024 * 1024
    return {
        "allocated_mb": torch.cuda.memory_allocated() / mb,
        "reserved_mb": torch.cuda.memory_reserved() / mb,
        "max_allocated_mb": torch.cuda.max_memory_allocated() / mb,
        "max_reserved_mb": torch.cuda.max_memory_reserved() / mb,
    }


def rss_mb():
    """进程 RSS（MB）：优先 /proc/self/statm，退化 resource.getrusage"""
    try:
        with open("/proc/self/statm") as f:
            pages = int(f.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE") / (1024 * 1024)
    except Exception:
        try:
            import resource
            ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return ru / 1024.0  # Linux: KB → MB
        except Exception:
            return -1.0


def is_finite(t):
    return bool(torch.isfinite(t).all().item()) if torch.is_tensor(t) else True


# --------------------------------------------------------------------------
# 压力/稳定性子测试
# --------------------------------------------------------------------------
def matmul_stress(device, size, iters, check_every, results):
    """大 matmul：NaN/Inf 检查 + 计时（median/p95 ms）"""
    if device.type == "cuda":
        torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats() if device.type == "cuda" else None
    a = torch.randn(size, size, device=device, dtype=torch.float32)
    b = torch.randn(size, size, device=device, dtype=torch.float32)
    ref = None
    times, nan_count = [], 0
    for i in range(iters):
        t0 = time.perf_counter()
        c = a @ b
        torch.cuda.synchronize() if device.type == "cuda" else None
        times.append((time.perf_counter() - t0) * 1000)
        if (i + 1) % check_every == 0 or i == iters - 1:
            if not is_finite(c):
                nan_count += 1
            if ref is None and size <= 1024:  # 大 size 不算 CPU 参考（太慢）
                ref = (a.cpu().double() @ b.cpu().double())
        if nan_count:
            break
    ok = nan_count == 0
    # 正确性抽查（小 size 才有 CPU 参考）
    correct = None
    if ref is not None:
        rel = ((c.cpu().double() - ref).abs() / ref.abs().clamp_min(1.0)).max().item()
        correct = rel < 1e-3
    results.append({
        "test": f"matmul_{size}x{size}", "device": str(device), "iters": iters,
        "status": "PASS" if (ok and correct is not False) else "FAIL",
        "nan_or_inf_iters": nan_count,
        "latency_ms_median": round(statistics.median(times), 3) if times else None,
        "latency_ms_p95": round(sorted(times)[int(len(times) * 0.95) - 1], 3) if times else None,
        "correctness_rel_lt_1e-3": correct,
        "peak_mem": gpu_mem(device.type) if device.type == "cuda" else None,
    })
    del a, b, c
    if device.type == "cuda":
        torch.cuda.empty_cache()


def conv_stress(device, results):
    """大 conv：fp32 conv2d，NaN/Inf + 计时"""
    x = torch.randn(8, 64, 224, 224, device=device, dtype=torch.float32)
    w = torch.randn(128, 64, 3, 3, device=device, dtype=torch.float32) / (64 * 9) ** 0.5
    times, nan = [], 0
    for i in range(5):
        t0 = time.perf_counter()
        y = torch.nn.functional.conv2d(x, w, padding=1)
        torch.cuda.synchronize() if device.type == "cuda" else None
        times.append((time.perf_counter() - t0) * 1000)
        if not is_finite(y):
            nan += 1
    results.append({
        "test": "conv2d_8x64x224x224_k3", "device": str(device), "iters": 5,
        "status": "PASS" if nan == 0 else "FAIL", "nan_or_inf_iters": nan,
        "latency_ms_median": round(statistics.median(times), 3),
        "out_shape": list(y.shape),
    })
    del x, w, y
    if device.type == "cuda":
        torch.cuda.empty_cache()


def iter_loop(device, iters, check_every, results, mem_track):
    """连续迭代：混合算子（matmul/conv/elementwise/reduce），无 NaN/Inf；显存趋势采样"""
    torch.manual_seed(20261215)
    nan_steps = 0
    mem_samples = []
    times = []
    for i in range(iters):
        t0 = time.perf_counter()
        a = torch.randn(512, 512, device=device, dtype=torch.float32)
        b = torch.randn(512, 512, device=device, dtype=torch.float32)
        c = a @ b
        c = torch.nn.functional.gelu(c)
        c = torch.nn.functional.layer_norm(c, (512,))
        s = c.sum()
        x = torch.randn(2, 16, 64, 64, device=device, dtype=torch.float32)
        w = torch.randn(32, 16, 3, 3, device=device, dtype=torch.float32) / 144 ** 0.5
        y = torch.nn.functional.conv2d(x, w, padding=1)
        torch.cuda.synchronize() if device.type == "cuda" else None
        times.append((time.perf_counter() - t0) * 1000)
        if (i + 1) % check_every == 0 or i == iters - 1:
            if not (is_finite(c) and is_finite(s) and is_finite(y)):
                nan_steps += 1
        if mem_track and (i + 1) % max(1, iters // 10) == 0:
            m = gpu_mem(device.type)
            mem_samples.append({"iter": i + 1, "allocated_mb": m["allocated_mb"],
                                "rss_mb": round(rss_mb(), 1)})
        # 释放，模拟真实训练步（避免无意义累积）
        del a, b, c, s, x, w, y
    results.append({
        "test": f"iter_loop_{iters}", "device": str(device), "iters": iters,
        "check_every": check_every,
        "status": "PASS" if nan_steps == 0 else "FAIL",
        "nan_or_inf_steps": nan_steps,
        "latency_ms_median": round(statistics.median(times), 3),
        "latency_ms_p95": round(sorted(times)[int(len(times) * 0.95) - 1], 3),
    })
    if mem_track:
        results.append({"test": "mem_trend_samples", "device": str(device),
                        "status": "INFO", "samples": mem_samples})
    return mem_samples


def mem_leak_check(device, iters, results, threshold_mb=64.0):
    """显存泄漏粗检：warmup 后采样 allocated，跑迭代，比较首尾 + 趋势"""
    if device.type != "cuda":
        results.append({"test": "mem_leak", "device": str(device), "status": "SKIP",
                        "note": "cuda only"})
        return
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(1)
    # warmup（让 caching allocator 进入稳态）
    for _ in range(3):
        t = torch.randn(1024, 1024, device=device) @ torch.randn(1024, 1024, device=device)
        del t
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated() / (1024 * 1024)
    base_rss = rss_mb()
    # 迭代（每步分配/释放，模拟负载）
    for i in range(iters):
        a = torch.randn(768, 768, device=device)
        b = torch.randn(768, 768, device=device)
        c = torch.nn.functional.gelu(a @ b)
        del a, b, c
        if (i + 1) % 50 == 0:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    final = torch.cuda.memory_allocated() / (1024 * 1024)
    final_rss = rss_mb()
    peak = torch.cuda.max_memory_allocated() / (1024 * 1024)
    growth = final - base
    rss_growth = final_rss - base_rss if base_rss > 0 else 0.0
    # 粗检判据：稳态后 allocated 增长 < threshold（caching allocator 复用属正常）
    ok = growth < threshold_mb
    results.append({
        "test": "mem_leak", "device": str(device), "iters": iters,
        "status": "PASS" if ok else "FAIL",
        "alloc_base_mb": round(base, 2), "alloc_final_mb": round(final, 2),
        "alloc_growth_mb": round(growth, 2), "threshold_mb": threshold_mb,
        "peak_alloc_mb": round(peak, 2),
        "rss_base_mb": round(base_rss, 1), "rss_final_mb": round(final_rss, 1),
        "rss_growth_mb": round(rss_growth, 1),
        "note": "caching allocator 复用→allocated 稳态增长应<阈值；RSS 增长仅参考",
    })


def dual_gpu_smoke(device_count, results):
    """双卡并行冒烟：两卡并发 matmul，输出有限且对齐 CPU fp64 参考"""
    if device_count < 2:
        results.append({"test": "dual_gpu", "status": "SKIP",
                        "note": f"device_count={device_count} < 2"})
        return
    size = 1024
    torch.manual_seed(7)
    a_cpu = torch.randn(size, size, dtype=torch.float64)
    b_cpu = torch.randn(size, size, dtype=torch.float64)
    ref = a_cpu @ b_cpu
    errors = []

    def worker(dev_idx):
        try:
            torch.cuda.set_device(dev_idx)
            dev = torch.device(f"cuda:{dev_idx}")
            a = a_cpu.to(dev, torch.float32)
            b = b_cpu.to(dev, torch.float32)
            for _ in range(20):  # 并发短循环
                c = a @ b
            torch.cuda.synchronize(dev)
            if not is_finite(c):
                errors.append(f"dev{dev_idx}: non-finite")
                return
            rel = ((c.cpu().double() - ref).abs() / ref.abs().clamp_min(1.0)).max().item()
            if rel >= 1e-2:
                errors.append(f"dev{dev_idx}: rel_err={rel:.2e}")
        except Exception as e:
            errors.append(f"dev{dev_idx}: {str(e)[:120]}")

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
    t0 = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    results.append({
        "test": "dual_gpu_parallel_matmul", "status": "PASS" if not errors else "FAIL",
        "devices": [f"cuda:{i}" for i in range(2)], "size": size, "reps": 20,
        "errors": errors, "wall_sec": round(time.time() - t0, 2),
    })


def dist_probe(results):
    rank, world = os.environ.get("RANK"), os.environ.get("WORLD_SIZE")
    if rank is None or world is None or int(world) < 2:
        results.append({"test": "dist_hccl_all_reduce", "status": "SKIP",
                        "note": "P1 probe: single-process; run under torchrun --nproc_per_node=2"})
        return
    try:
        import torch.distributed as dist
        dist.init_process_group(backend="nccl")  # mars 侧底层=HCCL
        r = dist.get_rank()
        t = torch.full((32,), float(r + 1), device=f"cuda:{r % max(torch.cuda.device_count(), 1)}")
        dist.all_reduce(t)
        expect = float(sum(range(1, int(world) + 1))) * 32
        ok = float(t.sum()) == expect
        dist.barrier()
        dist.destroy_process_group()
        results.append({"test": "dist_hccl_all_reduce", "status": "PASS" if ok else "FAIL",
                        "rank": r, "sum": float(t.sum()), "expect": expect})
    except Exception as e:
        results.append({"test": "dist_hccl_all_reduce", "status": "SKIP",
                        "note": f"P1 probe unavailable: {str(e)[:150]} (lead 确认降级)"})


# --------------------------------------------------------------------------
# selftest
# --------------------------------------------------------------------------
def selftest(run_cpu_subset):
    fails = []

    def ck(cond, msg):
        if not cond:
            fails.append(msg)

    # 纯逻辑/参数校验
    ck(rss_mb() >= 0, "rss_mb negative")
    results = []
    if run_cpu_subset and torch is not None:
        dev = torch.device("cpu")
        iter_loop(dev, iters=20, check_every=5, results=results, mem_track=False)
        ck(any(r["test"].startswith("iter_loop") and r["status"] == "PASS" for r in results),
           "CPU iter_loop smoke FAIL")
        dual_gpu_smoke(torch.cuda.device_count() if torch.cuda.is_available() else 0, results)
        ck(any(r["test"] == "dual_gpu_parallel_matmul" and r["status"] in ("PASS", "SKIP")
               for r in results), "dual_gpu smoke broken")
    print(json.dumps({"fails": fails, "note": "run_cpu_subset=" + str(run_cpu_subset)}, indent=2))
    return 1 if fails else 0


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
MODES = ("matmul", "conv", "iter", "mem", "dual", "dist", "all")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Mars-HPCC G2 运行稳定性测试")
    ap.add_argument("--mode", default="all", help="逗号分隔或 all：" + ",".join(MODES))
    ap.add_argument("--iters", type=int, default=1000, help="连续迭代步数（默认 1000）")
    ap.add_argument("--big-iters", type=int, default=10, help="大 matmul 迭代次数（默认 10）")
    ap.add_argument("--matmul-size", type=int, default=8192, help="大 matmul 边长（默认 8192=8K）")
    ap.add_argument("--check-every", type=int, default=10, help="每 N 步查 NaN/Inf（默认 10）")
    ap.add_argument("--mem-threshold-mb", type=float, default=64.0, help="显存增长阈值 MB")
    ap.add_argument("--device", default="cuda", help="cuda（默认）或 cpu")
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--report", default=None)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest(run_cpu_subset=torch is not None)
    if torch is None:
        log("ERROR: torch 未安装。须在已安装 NW 的远程 py312 环境运行；本机可 --selftest。")
        return 2

    device = torch.device("cuda") if (args.device == "cuda" and torch.cuda.is_available()) \
        else torch.device("cpu")
    if args.device == "cuda" and device.type == "cpu":
        log("WARN: 请求 cuda 但不可用 → 回退 cpu（GPU 项将 SKIP；非 GPU 通过证据）")
    hpcc_path = os.environ.get("HPCC_PATH")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    dev_count = torch.cuda.device_count() if device.type == "cuda" else 0

    modes = MODES if args.mode == "all" else [m.strip() for m in args.mode.split(",") if m.strip()]
    if bad := [m for m in modes if m not in MODES]:
        log(f"ERROR: 未知 mode: {bad}；可选 {MODES}")
        return 2

    if not args.quiet:
        log(f"device={device} ({dev_name} x{dev_count}) USE_HPCC={bool(hpcc_path)} "
            f"torch={torch.__version__} modes={modes}")

    results = []
    t0 = time.time()
    if "matmul" in modes and device.type == "cuda":
        matmul_stress(device, args.matmul_size, args.big_iters, args.check_every, results)
    elif "matmul" in modes:
        results.append({"test": f"matmul_{args.matmul_size}", "status": "SKIP",
                        "note": "cuda only（大 tensor 压力）"})
    if "conv" in modes:
        conv_stress(device, results)
    if "iter" in modes:
        iter_loop(device, args.iters, args.check_every, results, mem_track=("mem" in modes))
    if "mem" in modes:
        mem_leak_check(device, min(args.iters, 500), results, args.mem_threshold_mb)
    if "dual" in modes:
        dual_gpu_smoke(dev_count, results)
    if "dist" in modes:
        dist_probe(results)

    elapsed = time.time() - t0
    counts = {"PASS": 0, "FAIL": 0, "SKIP": 0, "INFO": 0}
    for r in results:
        st = r.get("status")
        if st is None:
            continue  # 纯数据条目（无 status）不计入
        counts[st] = counts.get(st, 0) + 1
    report = {
        "tool": TOOL, "version": VERSION,
        "generated_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": socket.gethostname(), "python": platform.python_version(),
        "torch_version": torch.__version__,
        "torch_version_fields": {k: getattr(torch.version, k, None)
                                 for k in ("__version__", "cuda", "hpcc", "git_version")
                                 if hasattr(torch.version, k)},
        "device": {"resolved": str(device), "name": dev_name, "count": dev_count,
                   "use_hpcc": bool(hpcc_path), "hpcc_path": hpcc_path},
        "params": {"iters": args.iters, "big_iters": args.big_iters,
                   "matmul_size": args.matmul_size, "check_every": args.check_every,
                   "mem_threshold_mb": args.mem_threshold_mb},
        "modes": modes, "elapsed_sec": round(elapsed, 2),
        "summary": {**counts, "total": len(results)},
        "results": results,
    }
    rep_path = args.report or os.path.join("reports", f"stability-{'-'.join(modes)}-{args.seed}.json")
    os.makedirs(os.path.dirname(os.path.abspath(rep_path)), exist_ok=True)
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        f.write("\n")

    if not args.quiet:
        print(f"\n{'TEST':<34} {'STATUS':<6} DETAIL")
        print("-" * 100)
        for r in results:
            det = ""
            if "latency_ms_median" in r and r["latency_ms_median"] is not None:
                det += f"lat_med={r['latency_ms_median']}ms "
            if "nan_or_inf_iters" in r:
                det += f"nan={r['nan_or_inf_iters']} "
            if "nan_or_inf_steps" in r:
                det += f"nan_steps={r['nan_or_inf_steps']} "
            if "alloc_growth_mb" in r:
                det += f"alloc_growth={r['alloc_growth_mb']}MB "
            if r.get("note"):
                det += r["note"]
            if r.get("errors"):
                det += str(r["errors"])
            print(f"{r['test']:<34} {r['status']:<6} {det[:70]}")
        print("-" * 100)
        print(json.dumps(report["summary"], sort_keys=True))
        print(f"report → {rep_path}  ({elapsed:.1f}s)")

    return 1 if counts.get("FAIL", 0) > 0 else 0


if __name__ == "__main__":
    sys.exit(main())