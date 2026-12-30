"""All-reduce between all training GPUs (run.sh runs this under a timeout: a broken NCCL hangs instead of failing)."""
import ctypes
import os
import time

import torch
import torch.distributed as dist

r = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(r)
dist.init_process_group("nccl")
x = torch.full((1 << 24,), float(r + 1), device="cuda")
dist.all_reduce(x)
n = dist.get_world_size()
assert bool((x == n * (n + 1) / 2).all()), "wrong all-reduce result"
t = time.time()
for _ in range(20):
    dist.all_reduce(x)
torch.cuda.synchronize()
if r == 0:
    v = ctypes.c_int()  # torch.cuda.nccl.version() is the build-time version, not the library that is loaded
    ctypes.CDLL("libnccl.so.2").ncclGetVersion(ctypes.byref(v))
    print(f"NCCL {v.value // 10000}.{v.value // 100 % 100}.{v.value % 100} OK on {n} GPUs: 64 MB all-reduce {(time.time() - t) * 50:.1f} ms", flush=True)
dist.destroy_process_group()
