#!/usr/bin/env python3
"""Download everything the 2026-12-23 No-L_sem + SC 100K campaign needs into $ROOT.

Run on ANY machine with internet (no GPU/torch needed). Fully idempotent and shares
$ROOT directly with experiments/2026-12-20_siglip2_sitl (already-downloaded data,
wheels, repos, models, ADM files, and 100K reference ckpt are reused automatically).

    python3 -m pip install 'huggingface_hub>=0.27,<1'
    python3 fetch_assets.py /big/disk/coreg_root
    python3 fetch_assets.py /big/disk/coreg_root --only p17v2   # re-fetch once P17v2 50K uploads

Parts: wheels, repos, models, adm, eval, refs, data (optional: p17v2).
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
HERE = Path(__file__).resolve().parent
SHARD_FILES = ("lat.npy", "latf.npy", "off.npy", "jpg.bin")
DATA_REPO = "LamTNguyen/imagenet1k-sdvae-ftmse-fp16-wds"
REPOS = {
    "REPA": ("https://github.com/sihyun-yu/REPA.git", "67f714503e3892f993844aab088ffc5791c92613"),
    "REG": ("https://github.com/Martinser/REG.git", "dc3b6bbbcbdb109e7af7090907f83ef93a462158"),
    "guided-diffusion": ("https://github.com/openai/guided-diffusion.git", "22e0df8183507e13a7813f8d38d51b072ca1e67c"),
}
MODELS = {  # pinned revisions; only required weights
    "timm/vit_base_patch14_dinov2.lvd142m": ("4685c99dabffe5affac90bd99dbffd25801ae58d", ["config.json", "model.safetensors"]),
    "timm/vit_base_patch16_clip_224.openai": ("977e3dd0ec55ab8da155f2fbeb6b5f54948b6e3d", ["config.json", "*.bin", "*.safetensors"]),
    "stabilityai/sd-vae-ft-ema": ("f04b2c4b98319346dad8c65879f680b1997b204a", ["config.json", "diffusion_pytorch_model.safetensors"]),
}
REFS = {
    "dino_coreg_b_0100000.pt": ("Savoxism/p22-coreg-vreg-routing", "runs/p22-coreg-vreg-routing-h200-s0-coreg/checkpoints/0100000.pt"),
}
P17V2_CKPT = ("LamTNguyen/m2-cont-probe-100k-150k", "runs/p17v2_2stage_nolsem_sc_0to50k/checkpoints/stage1_0050000.pt")
P17V2_DST_NAME = "p17v2_stage1_0050000.pt"


def _torch_cuda() -> str:
    """cu128 on RTX 50xx or H100/H200 (or TORCH_CUDA=cu128), else cu126. Keep in step with env.sh."""
    if os.environ.get("TORCH_CUDA"):
        return os.environ["TORCH_CUDA"]
    try:
        names = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout
    except FileNotFoundError:
        names = ""
    return "cu128" if re.search(r"RTX (PRO )?[56]0[0-9]0|H[12]00", names) else "cu126"


def wheels(root: Path) -> None:
    tags = [f"manylinux_2_{i}_x86_64" for i in range(28, 4, -1)] + ["manylinux2014_x86_64", "manylinux2010_x86_64", "manylinux1_x86_64", "any"]
    train = "train_cu128" if _torch_cuda() == "cu128" else "train"
    plat = [x for p in tags for x in ("--platform", p)]
    for name, req in ((train, HERE / f"requirements-{train.replace('_', '-')}.txt"), ("adm", HERE / "requirements-adm.txt")):
        if name == "adm" and os.environ.get("ADM_BACKEND", "torch") != "tf":
            continue  # FID is scored with PyTorch
        d = root / "wheels" / name
        d.mkdir(parents=True, exist_ok=True)
        if len(list(d.glob("*.whl"))) >= 10:
            print(f"[wheels] {name}: already present ({len(list(d.iterdir()))} files), skipping", flush=True)
            continue
        tmp = root / "wheels" / ".tmp"
        tmp.mkdir(exist_ok=True)
        subprocess.run(
            [sys.executable, "-m", "pip", "download", "-q", "--no-cache-dir", "--only-binary=:all:",
             "--python-version", "3.11", "--implementation", "cp", *plat, "-d", str(d), "-r", str(req)],
            check=True,
            env={**os.environ, "TMPDIR": str(tmp)},
        )
        print(f"[wheels] {name}: {len(list(d.iterdir()))} files", flush=True)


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
    d = root / "adm"
    d.mkdir(parents=True, exist_ok=True)
    base = "https://openaipublic.blob.core.windows.net/diffusion/jul-2021/ref_batches"
    for name, url, size in (
        ("VIRTUAL_imagenet256_labeled.npz", f"{base}/imagenet/256/VIRTUAL_imagenet256_labeled.npz", 1_000_000_000),
        ("classify_image_graph_def.pb", f"{base}/classify_image_graph_def.pb", 90_000_000),
        ("inception-2015-12-05.pt", "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/metrics/inception-2015-12-05.pt", 90_000_000),
    ):
        f = d / name
        if not (f.is_file() and f.stat().st_size >= size):
            subprocess.run(["curl", "-fL", "--retry", "5", "-C", "-", "-sS", "-o", str(f) + ".part", url], check=True)
            os.replace(str(f) + ".part", f)
        assert f.stat().st_size >= size, f"{f} is too small"
    print("[adm] OK", flush=True)


def evalset(root: Path) -> None:
    d = root / "eval_assets"
    d.mkdir(parents=True, exist_ok=True)
    for n in ("val_2048_latents.pt", "imagenette500_probe.pt"):
        get(DATA_REPO, f"eval/{n}", d / n, "dataset")
    print("[eval] OK", flush=True)


def refs(root: Path) -> None:
    d = root / "refs"
    d.mkdir(parents=True, exist_ok=True)
    for local_name, (repo, remote_name) in REFS.items():
        get(repo, remote_name, d / local_name)
        print(f"[ref] {local_name}", flush=True)


def p17v2(root: Path) -> None:
    """Fetch P17v2 50K Stage 1 checkpoint (non-fatal warning if P17v2 is still finishing on HF)."""
    d = root / "refs"
    d.mkdir(parents=True, exist_ok=True)
    dst = d / P17V2_DST_NAME
    if dst.is_file() and dst.stat().st_size > 1_000_000_000:
        print(f"[p17v2] already present: {dst} ({dst.stat().st_size / 1e9:.2f} GB)", flush=True)
        return
    repo, remote_name = P17V2_CKPT
    try:
        get(repo, remote_name, dst)
        print(f"[p17v2] OK -> {dst} ({dst.stat().st_size / 1e9:.2f} GB)", flush=True)
    except Exception as e:
        print(
            f"[p17v2] WARNING: {repo}::{remote_name} not available yet ({type(e).__name__}: {e}).\n"
            f"        Once P17v2 finishes 50K, re-run: python3 fetch_assets.py {root} --only p17v2\n"
            f"        (Note: run1_b trains fresh from 0->100K by default; pass RESUME_P17=1 only to resume from 50K.)",
            flush=True,
        )


def data(root: Path, workers: int) -> None:
    d = root / "in1k_wds"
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


def write_manifest(root: Path) -> None:
    manifest = root / "MANIFEST_20261223.tsv"
    with open(manifest, "w") as f:
        for p in sorted(q for q in root.rglob("*") if q.is_file() and not q.is_symlink()):
            r = p.relative_to(root)
            if r.parts[0] in ("wheels", "adm", "eval_assets", "refs", "in1k_wds", "hf") and not any(x.startswith(".") for x in r.parts) and "_rgb" not in p.name:
                f.write(f"{p.stat().st_size}\t{r}\n")
    print(f"[manifest] wrote {manifest}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--only", default="wheels,repos,models,adm,eval,refs,data")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    a.root.mkdir(parents=True, exist_ok=True)
    todo = {
        "wheels": wheels, "repos": repos, "models": models, "adm": adm,
        "eval": evalset, "refs": refs, "p17v2": p17v2, "data": lambda r: data(r, a.workers),
    }
    for k in [x.strip() for x in a.only.split(",") if x.strip()]:
        todo[k](a.root)
    write_manifest(a.root)
    print(f"FETCH DONE -> {a.root}. Next on GPU machine: ROOT={a.root} bash run.sh setup", flush=True)
