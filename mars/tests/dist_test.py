#!/usr/bin/env python3
"""Distributed smoke test (hccl) for the pytorch-mars main line
(upstream main 2.17.0a0 baseline, traditional ProcessGroupNCCL backend).

Run conditions (mars/tests/ runner reproducibility gate):
  - run inside the venv with the built wheel installed; HPCC_PATH must be
    set (deployment contract: unset -> CPU fallback, not a GPU verification);
  - CUDA_VISIBLE_DEVICES must expose at least 2 GPUs (torchrun splits per
    rank; device_count must be >= nproc_per_node).

Usage: torchrun --nproc_per_node=2 dist_test.py

实跑记录：2026-12-25 远程实跑（Mars GPU 双卡，hccl，HTHPCC 3.10.2.6）
分布式 5/5 PASS（每 rank 5 项）；远程实跑命令与结果见 AGENTS.md §6。

Covers: process group init (hccl backend), all_reduce bit-exactness,
all_gather, broadcast, basic 2-rank training step sync.
Exit code: 0 = all pass, 1 = any fail.
"""
import os
import sys
import torch
import torch.distributed as dist

PASS = 0
FAIL = 0
FAILURES = []


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        if dist.get_rank() == 0:
            print(f"  PASS {name}")
    else:
        FAIL += 1
        FAILURES.append(name)
        print(f"  FAIL {name}  {detail}", file=sys.stderr)


def main():
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    torch.manual_seed(1234)
    # backend name varies by tree/stack: prefer nccl (cu-bridge maps to hccl),
    # fall back to hccl if the tree registers it under that name.
    avail = []
    if getattr(torch.distributed, "is_nccl_available", lambda: False)():
        avail.append("nccl")
    if getattr(torch.distributed, "is_hccl_available", lambda: False)():
        avail.append("hccl")
    backend = avail[0] if avail else "nccl"
    if rank == 0:
        print(f"  dist backend candidates: {avail or ['nccl(default)']}")
    dist.init_process_group(backend=backend, rank=rank, world_size=world)
    dev = torch.device(f"cuda:{rank % torch.cuda.device_count()}")
    torch.cuda.set_device(dev)

    # all_reduce bit-exact (integer sum)
    t = torch.full((1024,), float(rank + 1), device=dev)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    expect = float(sum(r + 1 for r in range(world))) * 1.0
    check(f"all_reduce_sum[r{rank}]", torch.equal(t, torch.full((1024,), expect, device=dev)),
          f"got {t[0].item()} want {expect}")

    # all_reduce mean fp32
    t2 = torch.ones(512, device=dev)
    dist.all_reduce(t2, op=dist.ReduceOp.SUM)
    t2 /= world
    check(f"all_reduce_mean[r{rank}]", torch.allclose(t2, torch.ones(512, device=dev), atol=1e-6))

    # all_gather
    if world == 2:
        lst = [torch.full((4,), float(rank), device=dev) for _ in range(world)]
        dist.all_gather(lst, lst[rank])
        ok = all(lst[i][0].item() == float(i) for i in range(world))
        check(f"all_gather[r{rank}]", ok)

    # broadcast
    t3 = torch.zeros(8, device=dev)
    if rank == 0:
        t3 += 7.0
    dist.broadcast(t3, src=0)
    check(f"broadcast[r{rank}]", torch.equal(t3, torch.full((8,), 7.0, device=dev)))

    # 2-rank training sync: grads averaged -> identical params
    torch.manual_seed(7)
    lin = torch.nn.Linear(8, 4).to(dev)
    opt = torch.optim.SGD(lin.parameters(), lr=0.1)
    x = torch.randn(16, 8, device=dev) * (rank + 1)
    y = torch.randn(16, 4, device=dev)
    opt.zero_grad()
    loss = torch.nn.functional.mse_loss(lin(x), y)
    loss.backward()
    # average grads across ranks (DDP-equivalent manual sync)
    for p in lin.parameters():
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        p.grad /= world
    opt.step()
    # all_gather requires device tensors under the nccl/hccl backend
    w0 = lin.weight.detach()
    gathered = [torch.zeros_like(w0) for _ in range(world)]
    dist.all_gather(gathered, w0)
    same = all(torch.equal(gathered[i].cpu(), w0.cpu()) for i in range(world))
    check(f"train_param_sync[r{rank}]", same)

    dist.barrier()
    dist.destroy_process_group()
    if rank == 0:
        print("\n" + "=" * 50)
        print(f"DIST TOTAL: {PASS + FAIL}  PASS: {PASS}  FAIL: {FAIL}")
        if FAILURES:
            print("FAILED:", ", ".join(FAILURES))
        print(f"DIST VERDICT: {'PASS' if FAIL == 0 else 'FAIL'}")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
