#!/usr/bin/env python3
"""P3.2 CPU check (gloo, 2 processes): sharded batch + allreduce_mean_grads_ == single-process full-batch gradient,
and DistributedResumableSampler shards concatenate to the exact single-process ResumableSampler global batches."""
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parent))


def worker(rank: int, world: int, port: int, out: dict):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    if sys.platform == "darwin":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
    import datetime
    dist.init_process_group("gloo", rank=rank, world_size=world, timeout=datetime.timedelta(seconds=120))
    from train_reg_vreg import allreduce_mean_grads_
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(16, 64), torch.nn.GELU(), torch.nn.Linear(64, 8))
    unused = torch.nn.Linear(3, 3)  # never receives grad on any rank
    g = torch.Generator().manual_seed(1)
    X, Y = torch.randn(256, 16, generator=g), torch.randn(256, 8, generator=g)
    ga = 2
    lb = 256 // world
    xs, ys = X[rank * lb:(rank + 1) * lb], Y[rank * lb:(rank + 1) * lb]
    for s0 in range(0, lb, lb // ga):
        sl = slice(s0, s0 + lb // ga)
        (torch.nn.functional.mse_loss(net(xs[sl]), ys[sl]) / ga).backward()
    n = allreduce_mean_grads_(list(net.parameters()) + list(unused.parameters()), world, bucket_bytes=1024)
    if rank == 0:
        out["grads"] = [p.grad.clone() for p in net.parameters()]
        out["n"] = n
    # sampler sharding
    from m2_wds_dataset import DistributedResumableSampler
    it = iter(DistributedResumableSampler(10_000, 256, 0, 123, rank, world))
    shard = [next(it) for _ in range(lb * 3)]
    lst = [None] * world
    dist.all_gather_object(lst, shard)
    if rank == 0:
        out["shards"] = lst
    dist.destroy_process_group()


def main():
    world = 2
    out = mp.Manager().dict()
    mp.spawn(worker, args=(world, 29000 + os.getpid() % 1000, out), nprocs=world, join=True)
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(16, 64), torch.nn.GELU(), torch.nn.Linear(64, 8))
    g = torch.Generator().manual_seed(1)
    X, Y = torch.randn(256, 16, generator=g), torch.randn(256, 8, generator=g)
    torch.nn.functional.mse_loss(net(X), Y).backward()
    err = max(float((a - p.grad).abs().max() / p.grad.abs().max()) for a, p in zip(out["grads"], net.parameters()))
    print(f"grad equivalence: reduced tensors={out['n']} max rel err={err:.2e}")
    assert out["n"] == 4 and err < 1e-5
    from m2_wds_dataset import ResumableSampler
    it = iter(ResumableSampler(10_000, 256, 0, 123))
    ref = [next(it) for _ in range(256 * 3)]
    lb = 256 // world
    merged = [x for b in range(3) for r in range(world) for x in out["shards"][r][b * lb:(b + 1) * lb]]
    assert merged == ref, "sharded batches != single-process global batches"
    print("sampler sharding: 3 global batches identical")
    print("PASS")


if __name__ == "__main__":
    main()
