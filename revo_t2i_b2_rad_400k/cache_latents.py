#!/usr/bin/env python3
"""Encode every BLIP3o image once with the SD-VAE and keep mean and std, so training never runs the VAE.

One process per GPU:   CUDA_VISIBLE_DEVICES=r python cache_latents.py --data-dir D --out-dir L --shard r/4
All shards present?    python cache_latents.py --data-dir D --out-dir L --check
Speed only:            ... --bench 30 --bench-json out.json     (writes no latents)

Per tar: <out>/<split>/<tar>.npy, float16 (n, 8, 32, 32) = [mean, std] before the 0.18215 scale, and <tar>.keys.json with
the sample key of each row. The .npy is renamed into place last, so an interrupted run resumes at the next missing tar.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from blip3o_data import SDVAEEncoder, _center_crop_resize_u8, latent_paths, list_blip3o_shards

IMG_EXTS = ("jpg", "png", "jpeg", "webp")


class ShardImages(torch.utils.data.IterableDataset):
    """Yields (tar index, keys, uint8 images) and, after the last batch of a tar, (tar index, n_images, None)."""

    def __init__(self, shards: list[str], bs: int, loop: bool = False):
        self.shards, self.bs, self.loop = shards, bs, loop

    def __iter__(self):
        from webdataset.tariterators import base_plus_ext

        wi = torch.utils.data.get_worker_info()
        mine = list(enumerate(self.shards))[(wi.id if wi else 0) :: (wi.num_workers if wi else 1)]
        while mine:
            for i, sp in mine:
                keys, ims, n = [], [], 0
                with tarfile.open(sp, "r:") as tf:
                    for m in tf:
                        key, ext = base_plus_ext(m.name)
                        if not m.isfile() or ext is None or ext.lower() not in IMG_EXTS:
                            continue
                        n += 1
                        try:
                            im = _center_crop_resize_u8(Image.open(io.BytesIO(tf.extractfile(m).read())))
                        except Exception:
                            continue  # broken image: no row, so the training loader drops the sample too
                        keys.append(key)
                        ims.append(im)
                        if len(ims) == self.bs:
                            yield i, keys, torch.stack(ims)
                            keys, ims = [], []
                if ims:
                    yield i, keys, torch.stack(ims)
                yield i, n, None
            if not self.loop:
                return


def _write(npy: Path, kj: Path, keys: list[str], parts: list[np.ndarray], n_img: int) -> None:
    lat = np.concatenate(parts)
    assert len(lat) == len(keys) == len(set(keys)), f"{npy}: rows and keys do not match"
    assert len(lat) >= 0.99 * n_img, f"{npy}: only {len(lat)} of {n_img} images decoded"
    assert np.isfinite(lat).all(), f"{npy}: non-finite latents"
    npy.parent.mkdir(parents=True, exist_ok=True)
    tmp = npy.with_name(f".{npy.name}.{os.getpid()}.tmp")
    kj.write_text(json.dumps(keys))
    with open(tmp, "wb") as f:
        np.save(f, lat)
    os.replace(tmp, npy)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--splits", default="journeydb,short-caption")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--bench", type=float, default=0.0, help="measure for this many seconds, write nothing")
    ap.add_argument("--bench-json", type=Path, default=None)
    a = ap.parse_args(argv)

    shards = list_blip3o_shards(a.data_dir, [s for s in a.splits.split(",") if s])
    assert shards, f"no tars under {a.data_dir}"
    if a.check:
        miss = [s for s in shards if not latent_paths(a.out_dir, s)[0].is_file()]
        assert not miss, f"{len(miss)} of {len(shards)} tars have no latents, e.g. {miss[:3]}"
        rows = sum(np.load(latent_paths(a.out_dir, s)[0], mmap_mode="r").shape[0] for s in shards)
        print(f"[latents] OK: {len(shards)} tars, {rows} images")
        return

    r, w = map(int, a.shard.split("/"))
    shards.sort(key=lambda s: (-os.path.getsize(s), s))  # big tars first, spread evenly over GPUs
    todo = shards if a.bench else [s for s in shards[r::w] if not latent_paths(a.out_dir, s)[0].is_file()]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
    vae = SDVAEEncoder(dev, dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32)
    if dev.type == "cuda" and not a.no_compile:
        vae.vae.encoder.compile(dynamic=False)
    loader = torch.utils.data.DataLoader(
        ShardImages(todo, a.bs, loop=bool(a.bench)), batch_size=None, num_workers=a.num_workers, pin_memory=dev.type == "cuda", prefetch_factor=4 if a.num_workers else None
    )
    acc: dict[int, tuple[list, list]] = {}
    n = batches = done = 0
    t0 = t_log = time.time()
    for i, keys, u8 in loader:
        if u8 is None:
            if not a.bench:
                ks, parts = acc.pop(i, ([], []))
                _write(*latent_paths(a.out_dir, todo[i]), ks, parts, keys)
                done += 1
                if time.time() - t_log > 60 or done == len(todo):
                    t_log = time.time()
                    print(f"[latents r{r}] {done}/{len(todo)} tars, {n} images, {n / (time.time() - t0):.0f} img/s", flush=True)
            continue
        k = len(u8)
        if k < a.bs:  # one fixed shape: no recompilation
            u8 = torch.cat([u8, u8[-1:].expand(a.bs - k, -1, -1, -1)])
        lat = vae.moments(u8)[:k].to(torch.float16).cpu().numpy()
        batches += 1
        if a.bench:
            if batches == 10:  # compilation and worker start are not part of the speed
                n, t0 = 0, time.time()
                continue
            n += k
            if batches > 10 and time.time() - t0 >= a.bench:
                break
            continue
        n += k
        ks, parts = acc.setdefault(i, ([], []))
        ks += keys
        parts.append(lat)
    if a.bench:
        rate = n / (time.time() - t0)
        print(f"[latents r{r}] bench {rate:.0f} img/s", flush=True)
        if a.bench_json:
            a.bench_json.write_text(json.dumps({"img_s": rate}))
    else:
        assert not acc and done == len(todo), (len(acc), done, len(todo))


if __name__ == "__main__":
    main()
