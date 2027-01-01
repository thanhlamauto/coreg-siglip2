#!/usr/bin/env python3
"""Draw the FID reference (50K images) and a disjoint 1,024-image validation set from the training tars.

Same seed and same tars give the same selection on every machine. Captions are unique, each tar gives images in
proportion to its size. Keeps ref_stats.npz, prompts_*.jsonl, val_1024.pt and the first 10K reference images.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import multiprocessing
import os
import random
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from blip3o_data import _center_crop_resize_u8, caption_hash, list_blip3o_shards

IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp")


def _scan(shard: str) -> int:
    with tarfile.open(shard, "r:") as tf:
        return sum(m.isfile() and m.name.endswith(".txt") for m in tf)


def _pick(job):
    """Up to `n` decoded samples of one shard, in a fixed random order, skipping the first `skip`."""
    shard, n, skip, seed, size = job
    out = []
    try:
        with tarfile.open(shard, "r:") as tf:
            b: dict[str, dict[str, tarfile.TarInfo]] = {}
            for m in tf:
                if m.isfile():
                    p = Path(m.name)
                    b.setdefault(str(p.with_suffix("")), {})[p.suffix.lower()] = m
            keys = sorted(b)
            random.Random(f"{seed}/{Path(shard).parent.name}/{Path(shard).name}").shuffle(keys)
            for k in keys[skip:]:
                if len(out) >= n:
                    break
                im_m = next((b[k][e] for e in IMG_EXTS if e in b[k]), None)
                if ".txt" not in b[k] or im_m is None:
                    continue
                cap = tf.extractfile(b[k][".txt"]).read().decode("utf-8", errors="replace").strip()
                if len(cap) < 5:
                    continue
                try:
                    im = Image.open(io.BytesIO(tf.extractfile(im_m).read()))
                    im.load()
                    chw = _center_crop_resize_u8(im, size).numpy()
                except Exception:
                    continue
                out.append((np.ascontiguousarray(chw.transpose(1, 2, 0)), cap, k))
    except Exception as e:
        print(f"[ref50k] warn: tar {shard}: {e}", flush=True)
    return shard, out


def _sample_to_disk(data_dir: Path, splits: list[str], n_ref: int, n_val: int, seed: int, ref_npy: Path, size: int = 256, procs: int = 0):
    """Draw n_val + n_ref samples with unique captions, each shard giving images in proportion to its size.

    Reference images are written one by one into an on-disk memmap, so RAM stays small.
    """
    shards = list_blip3o_shards(data_dir, splits)
    assert shards, f"No tar shards under {data_dir} for splits={splits}"
    need = n_ref + n_val
    procs = procs or min(16, os.cpu_count() or 1)
    slot = np.random.default_rng(seed).permutation(need)  # arrival order -> output row, so val and ref are mixed over shards
    val = np.zeros((n_val, size, size, 3), dtype=np.uint8)
    ref = np.lib.format.open_memmap(ref_npy, mode="w+", dtype=np.uint8, shape=(n_ref, size, size, 3))
    rows: list = [None] * need
    seen: set[str] = set()
    got = 0
    with multiprocessing.Pool(procs) as pool:
        counts = np.array(pool.map(_scan, shards, chunksize=4), dtype=np.int64)
        print(f"[ref50k] {len(shards)} shards, {counts.sum()} samples", flush=True)
        exact = need * counts / counts.sum()
        quota = np.floor(exact).astype(int)
        quota[np.argsort(-(exact - quota), kind="stable")[: need - quota.sum()]] += 1
        skip = np.zeros(len(shards), dtype=int)
        for _ in range(6):
            jobs = [(sp, int(q) + int(q > 0) * (2 + int(q) // 4), int(k), seed, size) for sp, q, k in zip(shards, quota, skip) if q > 0]
            want = {sp: int(q) for sp, q in zip(shards, quota)}
            for sp, items in pool.imap(_pick, jobs, chunksize=1):
                taken = 0
                for hwc, cap, key in items:
                    h = caption_hash(cap)
                    if taken >= want[sp] or got >= need:
                        break
                    if h in seen:
                        continue
                    seen.add(h)
                    r = int(slot[got])
                    (val if r < n_val else ref)[r if r < n_val else r - n_val] = hwc
                    rows[r] = (cap, Path(sp).parent.name, Path(sp).name, key)
                    got += 1
                    taken += 1
            if got >= need:
                break
            # duplicates or broken files left a gap: take it from further down the same shards
            skip = skip + np.array([q + int(q > 0) * (2 + q // 4) for q in quota])
            quota = np.ceil((need - got) * counts / counts.sum()).astype(int)
    assert got == need, f"Only collected {got}/{need} unique samples"
    ref.flush()
    return rows[:n_val], val, rows[n_val:], ref


def _keyed(job):
    shard, want, size = job
    with tarfile.open(shard, "r:") as tf:
        return [(i, _center_crop_resize_u8(Image.open(io.BytesIO(tf.extractfile(m).read())), size).numpy().transpose(1, 2, 0))
                for m in tf if m.isfile() and Path(m.name).suffix.lower() in IMG_EXTS and (i := want.get(str(Path(m.name).with_suffix("")))) is not None]


def _rebuild_ref10k(out_dir: Path, data_dir: Path, size: int = 256) -> None:
    dst = out_dir / "ref10k_imgs.npy"
    if dst.is_file():
        return
    rows = [json.loads(ln) for ln in (out_dir / "prompts_10k.jsonl").read_text().splitlines() if ln.strip()]
    by: dict[str, dict[str, int]] = {}
    for i, r in enumerate(rows):
        by.setdefault(str(data_dir / r["split"] / r["shard"]), {})[r["key"]] = i
    tmp = out_dir / "_tmp_ref10k.npy"
    arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(len(rows), size, size, 3))
    n = 0
    with multiprocessing.Pool(min(16, os.cpu_count() or 1)) as pool:
        for items in pool.imap_unordered(_keyed, [(sp, w, size) for sp, w in by.items()]):
            for i, hwc in items:
                arr[i] = hwc
                n += 1
    assert n == len(rows), f"rebuilt {n}/{len(rows)} oracle images"
    arr.flush()
    del arr
    os.replace(tmp, dst)
    print(f"[ref50k] rebuilt {dst} from shards")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=None, required=True)
    ap.add_argument("--out-dir", type=Path, default=None, required=True)
    ap.add_argument("--splits", default="journeydb,short-caption")
    ap.add_argument("--n-ref", type=int, default=50_000)
    ap.add_argument("--n-val", type=int, default=1_024)
    ap.add_argument("--n-ref10k", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out = args.out_dir
    stats_out = out / "ref_stats.npz"
    if not args.force and stats_out.is_file() and (out / "val_1024.pt").is_file():
        print(f"[ref50k] Local bundle already exists at {out}")
        _rebuild_ref10k(out, args.data_dir)
        return
    out.mkdir(parents=True, exist_ok=True)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    tmp_npy = out / "_tmp_ref50k_imgs.npy"
    val_rows, val_u8, ref_rows, ref_arr = _sample_to_disk(args.data_dir, splits, args.n_ref, args.n_val, args.seed, tmp_npy)

    # Held-out val set (uint8 CHW + captions). The trainer drops these captions from its stream.
    torch.save({"images_u8": torch.from_numpy(val_u8).permute(0, 3, 1, 2).contiguous(), "captions": [r[0] for r in val_rows], "splits": [r[1] for r in val_rows]}, out / "val_1024.pt")

    with open(out / "prompts_50k.jsonl", "w") as f50, open(out / "prompts_10k.jsonl", "w") as f10:
        for idx, (cap, sp, shard, key) in enumerate(ref_rows):
            line = json.dumps({"idx": idx, "caption": cap, "split": sp, "shard": shard, "key": key}, ensure_ascii=False) + "\n"
            f50.write(line)
            if idx < args.n_ref10k:
                f10.write(line)

    # First 10K reference images stay on this machine for the oracle cell
    r10 = np.lib.format.open_memmap(out / "ref10k_imgs.npy", mode="w+", dtype=np.uint8, shape=(min(args.n_ref10k, args.n_ref), *ref_arr.shape[1:]))
    for k in range(0, len(r10), 500):
        r10[k : k + 500] = ref_arr[k : min(k + 500, len(r10))]
    r10.flush()
    shape = ref_arr.shape
    del r10, ref_arr

    print(f"[ref50k] Computing ADM stats on {shape} ...", flush=True)
    subprocess.run([sys.executable, str(Path(__file__).with_name("score_adm.py")), "stats", str(tmp_npy), str(stats_out)], check=True)
    tmp_npy.unlink(missing_ok=True)

    counts: dict[str, int] = {}
    for r in ref_rows:
        counts[r[1]] = counts.get(r[1], 0) + 1
    meta = {
        "n_ref": args.n_ref,
        "n_val": args.n_val,
        "n_ref10k": args.n_ref10k,
        "seed": args.seed,
        "split_counts": counts,
        "stats_sha256": hashlib.sha256(stats_out.read_bytes()).hexdigest(),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[ref50k] Done: {meta}")


if __name__ == "__main__":
    main()
