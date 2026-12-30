#!/usr/bin/env python3
"""Download everything into $ROOT (about 80 GB, idempotent): fetch_assets.py ROOT [--only repos,models,adm,eval,data]
fetch_assets.py ROOT --ckpt STEP   milestone checkpoint of this run from $HF_REPO/$HF_PREFIX into $WORK/checkpoints
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
HERE = Path(__file__).resolve().parent
SHARD_FILES = ("lat.npy", "latf.npy", "off.npy", "jpg.bin")
DATA_REPO = "LamTNguyen/imagenet1k-sdvae-ftmse-fp16-wds"
REPOS = {
    "REPA": ("https://github.com/sihyun-yu/REPA.git", "67f714503e3892f993844aab088ffc5791c92613"),
    "guided-diffusion": ("https://github.com/openai/guided-diffusion.git", "22e0df8183507e13a7813f8d38d51b072ca1e67c"),
}
MODELS = {  # pinned revisions; only required weights
    "timm/vit_base_patch14_dinov2.lvd142m": ("4685c99dabffe5affac90bd99dbffd25801ae58d", ["config.json", "model.safetensors"]),
    "stabilityai/sd-vae-ft-ema": ("f04b2c4b98319346dad8c65879f680b1997b204a", ["config.json", "diffusion_pytorch_model.safetensors"]),
}


def repos(root: Path) -> None:
    for name, (url, rev) in REPOS.items():
        d = root / "repos" / name
        if not (d / ".git").is_dir():
            subprocess.run(["git", "clone", "-q", url, str(d)], check=True)
        subprocess.run(["git", "-C", str(d), "checkout", "-q", rev], check=True)
    print("[repos] OK", flush=True)


def models(root: Path) -> None:
    from huggingface_hub import snapshot_download
    for repo, (rev, files) in MODELS.items():
        snapshot_download(repo, revision=rev, allow_patterns=files, cache_dir=root / "hf" / "hub")
        main = root / "hf" / "hub" / f"models--{repo.replace('/', '--')}" / "refs" / "main"
        main.parent.mkdir(parents=True, exist_ok=True)
        main.write_text(rev)
        print("[model]", repo, flush=True)


def get(repo: str, name: str, dst: Path, repo_type: str = "model") -> None:
    from huggingface_hub import hf_hub_download
    if dst.is_file() and dst.stat().st_size > 0:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".dl_{dst.name}"
    p = hf_hub_download(repo, name, repo_type=repo_type, local_dir=tmp)
    os.replace(p, dst)
    shutil.rmtree(tmp, ignore_errors=True)


def adm(root: Path) -> None:
    d = Path(os.environ.get("ADM_DIR") or root / "adm")
    d.mkdir(parents=True, exist_ok=True)
    base = "https://openaipublic.blob.core.windows.net/diffusion/jul-2021/ref_batches"
    for name, url, size in (
        ("VIRTUAL_imagenet256_labeled.npz", f"{base}/imagenet/256/VIRTUAL_imagenet256_labeled.npz", 1_000_000_000),
        ("classify_image_graph_def.pb", f"{base}/classify_image_graph_def.pb", 90_000_000),
        ("inception-2015-12-05.pt", "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/metrics/inception-2015-12-05.pt", 90_000_000),
    ):
        f = d / name
        if not (f.is_file() and f.stat().st_size >= size):
            for k in range(4):   # openaipublic refuses to resume a partial file, so each try starts from zero
                if subprocess.run(["curl", "-fL", "-sS", "--connect-timeout", "30", "--speed-limit", "10000", "--speed-time", "60", "-o", str(f) + ".part", url]).returncode == 0: break
                print(f"[adm] {name}: download failed, try {k + 2}", flush=True)
            else: raise SystemExit(f"cannot download {url}")
            os.replace(str(f) + ".part", f)
        assert f.stat().st_size >= size, f"{f} is too small"
    print("[adm] OK", flush=True)


def evalset(root: Path) -> None:
    d = root / "eval_assets"
    d.mkdir(parents=True, exist_ok=True)
    for n in ("val_2048_latents.pt",):
        get(DATA_REPO, f"eval/{n}", d / n, "dataset")
    print("[eval] OK", flush=True)


def data(root: Path, workers: int) -> None:
    d = Path(os.environ.get("DATA_DIR") or root / "in1k_wds")
    (d / "shards").mkdir(parents=True, exist_ok=True)
    for n in ("index.npy", "labels.npy"):
        get(DATA_REPO, f"meta/{n}", d / n, "dataset")
    ok = lambda s: all((d / "shards" / f"{s:04d}" / f).is_file() and (d / "shards" / f"{s:04d}" / f).stat().st_size for f in SHARD_FILES)  # noqa: E731

    def chunk(i: int) -> None:
        ids = range(32 * i, 32 * i + 32)
        if all(map(ok, ids)):
            return
        tar, tmp = d / f".chunk_{i:02d}.tar", d / f".chunk_{i:02d}"
        get(DATA_REPO, f"chunks/shards_{ids[0]:04d}_{ids[-1]:04d}.tar", tar, "dataset")
        shutil.rmtree(tmp, ignore_errors=True)
        with tarfile.open(tar) as t:
            t.extractall(tmp, filter="data") if hasattr(tarfile, "data_filter") else t.extractall(tmp)
        src = sorted({p.parent for p in tmp.rglob("lat.npy")})
        assert [int(p.name) for p in src] == list(ids), f"chunk {i}: unexpected shards"
        for p in src:
            shutil.rmtree(d / "shards" / p.name, ignore_errors=True)
            os.replace(p, d / "shards" / p.name)
        shutil.rmtree(tmp)
        tar.unlink()
        print(f"[data] chunk {i + 1}/32", flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(chunk, range(int(os.environ.get("DATA_CHUNKS", "32")))))
    print("[data] OK", flush=True)


def ckpt(step: int) -> None:
    """Size-checked download of one milestone."""
    from huggingface_hub import HfApi
    repo, name = os.environ["HF_REPO"], f"{os.environ['HF_PREFIX']}/checkpoints/{step:07d}.pt"; dst = Path(os.environ["WORK"]) / "checkpoints" / f"{step:07d}.pt"
    info = HfApi(token=os.environ.get("HF_TOKEN") or None).get_paths_info(repo, [name])
    if not info: raise SystemExit(f"{repo} has no {name}")
    get(repo, name, dst); assert dst.stat().st_size == info[0].size, "size differs"; print(f"[ckpt] {dst}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("root", type=Path); ap.add_argument("--only", default="repos,models,adm,eval,data"); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--ckpt", type=int, default=0)
    a = ap.parse_args(); a.root.mkdir(parents=True, exist_ok=True)
    if a.ckpt: ckpt(a.ckpt)
    else:
        todo = {"repos": repos, "models": models, "adm": adm, "eval": evalset, "data": lambda r: data(r, a.workers)}
        for k in a.only.split(","): todo[k](a.root)
        print(f"FETCH_OK {a.root}", flush=True)
