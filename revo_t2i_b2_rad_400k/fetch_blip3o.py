#!/usr/bin/env python3
"""Download BLIP3o-256 9M subset (journeydb + short-caption), encoders, and GenEval prompts."""
from __future__ import annotations

import argparse
import os
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def fetch_geneval_prompts(out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.is_file() and out_path.stat().st_size > 10_000:
        print(f"[fetch] GenEval prompts already present: {out_path}")
        return
    url = "https://raw.githubusercontent.com/djghosh13/geneval/main/prompts/evaluation_metadata.jsonl"
    print(f"[fetch] Downloading {url} -> {out_path}")
    urllib.request.urlretrieve(url, str(out_path))
    n = sum(1 for ln in out_path.read_text().splitlines() if ln.strip())
    print(f"[fetch] GenEval prompts ready ({n} lines)")
    assert n == 553, f"Expected 553 GenEval prompts, got {n}"


MODELS = {  # pinned revisions, only the files that are read
    "Qwen/Qwen3-0.6B": ("c1899de289a04d12100db370d81485cdf75e47ca", ["*.json", "merges.txt", "model.safetensors"]),
    "stabilityai/sd-vae-ft-mse": ("31f26fdeee1355a5c34592e401dd41e45d25a493", ["config.json", "diffusion_pytorch_model.safetensors"]),
    "timm/vit_base_patch14_dinov2.lvd142m": ("4685c99dabffe5affac90bd99dbffd25801ae58d", ["config.json", "model.safetensors"]),
    "facebook/mask2former-swin-small-coco-instance": ("1b7ac418a0f3cb5edfc5037e488d53587b8bb76b", ["*.json", "model.safetensors"]),
}
DATA_REPO, DATA_REV = "diffusion-bench/blip3o-256", "4f81339b70b0685eb3c90dcf525f835f9bfe9436"
INCEPTION_URL = "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/metrics/inception-2015-12-05.pt"


def fetch_models(inception: Path) -> None:
    from huggingface_hub import constants, snapshot_download

    for repo, (rev, files) in MODELS.items():
        snapshot_download(repo, revision=rev, allow_patterns=files)
        ref = Path(constants.HF_HUB_CACHE) / f"models--{repo.replace('/', '--')}" / "refs" / "main"  # so that offline loading finds it
        ref.parent.mkdir(parents=True, exist_ok=True)
        ref.write_text(rev)
        print(f"[fetch] model {repo}", flush=True)
    import open_clip

    open_clip.create_model("ViT-L-14", pretrained="openai")
    if not inception.is_file():
        tmp = inception.with_suffix(".part")
        urllib.request.urlretrieve(INCEPTION_URL, str(tmp))
        assert tmp.stat().st_size > 90_000_000, "truncated Inception file"
        os.replace(tmp, inception)
    print("[fetch] models OK", flush=True)


def fetch_blip3o(data_dir: Path, splits: list[str], max_shards_per_split: int = 0) -> None:
    from huggingface_hub import HfApi, snapshot_download

    data_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    patterns: list[str] = []
    sizes: dict[str, int] = {}
    for sp in splits:
        found = {f.path: f.size for f in api.list_repo_tree(DATA_REPO, revision=DATA_REV, path_in_repo=sp, repo_type="dataset") if f.path.endswith(".tar")}
        chosen = sorted(found)[:max_shards_per_split] if max_shards_per_split > 0 else sorted(found)
        print(f"[fetch] Split {sp}: {len(chosen)}/{len(found)} shards, {sum(found[f] for f in chosen) / 1e9:.1f} GB")
        sizes.update({f: found[f] for f in chosen})
        patterns.extend(chosen if max_shards_per_split > 0 else [f"{sp}/*.tar"])

    print(f"[fetch] Downloading BLIP3o splits={splits} to {data_dir}")
    t0 = time.time()
    snapshot_download(
        repo_id=DATA_REPO,
        revision=DATA_REV,
        repo_type="dataset",
        local_dir=str(data_dir),
        allow_patterns=patterns,
        max_workers=16,
    )
    bad = [f for f, n in sizes.items() if not (data_dir / f).is_file() or (data_dir / f).stat().st_size != n]
    assert not bad, f"{len(bad)} shards missing or truncated, e.g. {bad[:3]}"
    dt = time.time() - t0
    print(f"[fetch] verified {len(sizes)} shards, {sum(sizes.values()) / 1e9:.1f} GB in {dt:.0f}s = {sum(sizes.values()) * 8 / 1e6 / max(dt, 1e-3):.0f} Mbps")
    total_bytes = 0
    for sp in splits:
        tars = sorted((data_dir / sp).glob("*.tar"))
        sz = sum(t.stat().st_size for t in tars)
        total_bytes += sz
        print(f"[fetch] {sp}: {len(tars)} tars, {sz / 1e9:.2f} GB")
    print(f"[fetch] BLIP3o staging complete: {total_bytes / 1e9:.2f} GB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--geneval-prompts", type=Path, required=True)
    ap.add_argument("--inception", type=Path, required=True)
    ap.add_argument("--splits", default="journeydb,short-caption")
    ap.add_argument("--max-shards-per-split", type=int, default=0, help=">0 only for tiny smoke tests")
    ap.add_argument("--skip-models", action="store_true")
    ap.add_argument("--skip-data", action="store_true")
    args = ap.parse_args()

    fetch_geneval_prompts(args.geneval_prompts)
    if not args.skip_models:
        fetch_models(args.inception)
    if not args.skip_data:
        splits = [s.strip() for s in args.splits.split(",") if s.strip()]
        fetch_blip3o(args.data_dir, splits, max_shards_per_split=args.max_shards_per_split)


if __name__ == "__main__":
    main()
