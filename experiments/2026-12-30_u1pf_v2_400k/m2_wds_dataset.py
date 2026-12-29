#!/usr/bin/env python3
"""Picklable ImageNet-1K SD-VAE WDS Dataset & deterministic M2 ResumableSampler for spawn workers."""
from __future__ import annotations

import io
import resource
from collections import OrderedDict
from pathlib import Path

import numpy as np
import PIL.Image
import torch
from torch.utils.data import Dataset, Sampler


def raise_nofile(target: int = 262_144) -> int:
    """Raise soft RLIMIT_NOFILE up to min(target, hard) so all 1,024 WDS shards stay cached."""
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        new_soft = target if hard == resource.RLIM_INFINITY else min(max(soft, target), hard)
        if new_soft > soft:
            resource.setrlimit(resource.RLIMIT_NOFILE, (new_soft, hard))
            return new_soft
        return soft
    except (ValueError, OSError):
        return 1024


def worker_init_fn(_worker_id: int) -> None:
    """Restrict intra-op torch threads and raise RLIMIT_NOFILE per spawned DataLoader worker."""
    raise_nofile()
    torch.set_num_threads(1)


class WdsLatents(Dataset):
    """Loads cached SD-VAE fp16 moments and RGB JPEG bytes from 1,024 mmap shards."""

    def __init__(self, root: Path, cache: int = 32):
        raise_nofile()
        self.root = Path(root)
        self.index = np.load(self.root / "index.npy")
        self.labels = np.load(self.root / "labels.npy")
        self.cache_size = cache
        self._cache: OrderedDict[int, dict] = OrderedDict()

    def __len__(self) -> int:
        return len(self.labels)

    def _shard(self, sid: int) -> dict:
        hit = self._cache.get(sid)
        if hit is not None:
            self._cache.move_to_end(sid)
            return hit
        d = self.root / "shards" / f"{sid:04d}"
        hit = {
            "lat": np.load(d / "lat.npy", mmap_mode="r"),
            "latf": np.load(d / "latf.npy", mmap_mode="r"),
            "off": np.load(d / "off.npy"),
            "jpg": np.memmap(d / "jpg.bin", dtype=np.uint8, mode="r"),
        }
        self._cache[sid] = hit
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return hit

    def __getitem__(self, item):
        idx, flip = item
        sid, pos = (int(v) for v in self.index[idx])
        sh = self._shard(sid)
        latent = torch.from_numpy(np.array(sh["latf" if flip else "lat"][pos]))
        a, b = int(sh["off"][pos]), int(sh["off"][pos + 1])
        with PIL.Image.open(io.BytesIO(sh["jpg"][a:b].tobytes())) as im:
            arr = np.asarray(im.convert("RGB"))
        if flip:
            arr = arr[:, ::-1]
        image = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))
        return image, latent, int(self.labels[idx])


class LatentOnlyWds(Dataset):
    """Fast latent-only loader over the same 1,024 mmap shards (zero JPEG/PIL decode overhead)."""

    def __init__(self, root: Path, cache: int = 128):
        self.root = Path(root)
        self.index = np.load(self.root / "index.npy")
        self.labels = np.load(self.root / "labels.npy")
        self.cache_size = cache
        self._cache: OrderedDict[int, dict] = OrderedDict()

    def __len__(self) -> int:
        return len(self.labels)

    def _shard(self, sid: int) -> dict:
        hit = self._cache.get(sid)
        if hit is not None:
            self._cache.move_to_end(sid)
            return hit
        d = self.root / "shards" / f"{sid:04d}"
        hit = {
            "lat": np.load(d / "lat.npy", mmap_mode="r"),
            "latf": np.load(d / "latf.npy", mmap_mode="r"),
        }
        self._cache[sid] = hit
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return hit

    def __getitem__(self, item):
        idx, flip = item
        sid, pos = (int(v) for v in self.index[idx])
        sh = self._shard(sid)
        latent = torch.from_numpy(np.array(sh["latf" if flip else "lat"][pos], copy=True))
        return latent, int(self.labels[idx])


class ResumableSampler(Sampler):
    """Exact deterministic M2 batch order (seed=0, bs=256)."""

    def __init__(self, n: int, g_bs: int, seed: int, start_st: int):
        self.n, self.g_bs, self.seed, self.start_st = n, g_bs, seed, start_st
        self.steps_per_epoch = n // g_bs

    def __iter__(self):
        epoch = self.start_st // self.steps_per_epoch
        step_in_ep = self.start_st % self.steps_per_epoch
        while True:
            g = torch.Generator().manual_seed(self.seed * 100003 + epoch)
            perm = torch.randperm(self.n, generator=g)[: self.steps_per_epoch * self.g_bs]
            flips = torch.rand(len(perm), generator=g) < 0.5
            p_list = perm.tolist()
            f_list = flips.tolist()
            for st_ep in range(step_in_ep, self.steps_per_epoch):
                b_start = st_ep * self.g_bs
                b_end = b_start + self.g_bs
                for idx_v, fl_v in zip(p_list[b_start:b_end], f_list[b_start:b_end]):
                    yield (idx_v, fl_v)
            step_in_ep = 0
            epoch += 1


class DistributedResumableSampler(Sampler):
    """Exact rank-sharded M2 deterministic global batch sampler (seed=0, global_bs=256)."""

    def __init__(self, n: int, g_bs: int, seed: int, start_st: int, rank: int, world_size: int):
        assert g_bs % world_size == 0, f"global_bs={g_bs} must be divisible by world_size={world_size}"
        self.n = n
        self.g_bs = g_bs
        self.local_bs = g_bs // world_size
        self.seed = seed
        self.start_st = start_st
        self.rank = rank
        self.world_size = world_size
        self.steps_per_epoch = n // g_bs

    def __iter__(self):
        epoch = self.start_st // self.steps_per_epoch
        step_in_ep = self.start_st % self.steps_per_epoch
        while True:
            g = torch.Generator().manual_seed(self.seed * 100003 + epoch)
            perm = torch.randperm(self.n, generator=g)[: self.steps_per_epoch * self.g_bs]
            flips = torch.rand(len(perm), generator=g) < 0.5
            p_list = perm.tolist()
            f_list = flips.tolist()
            for st_ep in range(step_in_ep, self.steps_per_epoch):
                b_start = st_ep * self.g_bs + self.rank * self.local_bs
                b_end = b_start + self.local_bs
                for idx_v, fl_v in zip(p_list[b_start:b_end], f_list[b_start:b_end]):
                    yield (idx_v, fl_v)
            step_in_ep = 0
            epoch += 1
