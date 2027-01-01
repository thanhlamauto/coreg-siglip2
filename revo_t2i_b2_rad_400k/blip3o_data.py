"""BLIP3o-256 (9M subset: journeydb + short-caption) WebDataset loader + frozen Qwen3-0.6B & SD-VAE wrappers.

Sets TOKENIZERS_PARALLELISM=false to avoid multiprocessing deadlocks with DataLoader workers.
"""
from __future__ import annotations

import hashlib
import json
import os
from functools import partial
from itertools import islice
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from PIL import Image

DEFAULT_SPLITS = ("journeydb", "short-caption")
QWEN3_MODEL_ID = "Qwen/Qwen3-0.6B"
SDVAE_MODEL_ID = "stabilityai/sd-vae-ft-mse"
SDVAE_SCALE = 0.18215


def list_blip3o_shards(data_dir: str | Path, splits=DEFAULT_SPLITS) -> list[str]:
    shards: list[str] = []
    for sp in splits:
        sp_dir = Path(data_dir) / sp
        if sp_dir.is_dir():
            shards.extend(str(f) for f in sorted(sp_dir.glob("*.tar")))
    return shards


def caption_hash(cap: str) -> str:
    return hashlib.blake2b(cap.strip().encode("utf-8"), digest_size=8).hexdigest()


def latent_paths(latent_dir: str | Path, shard: str | Path) -> tuple[Path, Path]:
    """(rows, keys) files written by cache_latents.py for one tar."""
    sp = Path(shard)
    d = Path(latent_dir) / sp.parent.name
    return d / f"{sp.stem}.npy", d / f"{sp.stem}.keys.json"


def sample_latents(lat: torch.Tensor, device: torch.device, sample: bool = True) -> torch.Tensor:
    """Cached [mean, std] -> a scaled latent, with fresh VAE noise every time as on-the-fly encoding has."""
    mean, std = lat.to(device, non_blocking=True).float().chunk(2, dim=1)
    return (mean + std * torch.randn_like(std) if sample else mean) * SDVAE_SCALE


class _AttachLatent:
    """Adds the cached row to each raw sample. Runs before the shuffle, so each tar's rows are read in order."""

    def __init__(self, latent_dir: str | Path):
        self.dir, self.url, self.rows, self.arr = latent_dir, None, {}, None

    def __call__(self, sample: dict):
        if sample["__url__"] != self.url:
            self.url = sample["__url__"]
            npy, kj = latent_paths(self.dir, self.url)
            self.rows = {k: i for i, k in enumerate(json.loads(kj.read_text()))}
            self.arr = np.load(npy, mmap_mode="r")
        i = self.rows.get(sample["__key__"])
        if i is None:
            return None  # image that could not be decoded when caching
        sample["__lat__"] = np.array(self.arr[i])
        return sample


def _center_crop_resize_u8(img: Image.Image, image_size: int = 256) -> torch.Tensor:
    if img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    if w != h:
        s = min(w, h)
        left = (w - s) // 2
        top = (h - s) // 2
        img = img.crop((left, top, left + s, top + s))
    if img.size != (image_size, image_size):
        img = img.resize((image_size, image_size), resample=Image.BICUBIC)
    arr = np.asarray(img, dtype=np.uint8)
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


def _decode_sample(sample: dict, image_size: int = 256, exclude: frozenset = frozenset()):
    img = sample.get("jpg") or sample.get("png") or sample.get("jpeg") or sample.get("webp")
    if img is None:
        return None
    cap_raw = sample.get("txt", b"")
    if isinstance(cap_raw, bytes):
        cap = cap_raw.decode("utf-8", errors="replace").strip()
    else:
        cap = str(cap_raw).strip()
    if not cap or caption_hash(cap) in exclude:
        return None
    return _center_crop_resize_u8(img, image_size), cap, sample.get("__lat__")


def blip3o_loader(
    data_dir: str | Path,
    splits=DEFAULT_SPLITS,
    batch_size: int = 64,
    num_workers: int = 8,
    epoch: int = 0,
    steps_per_epoch: int = 1000,
    seed: int = 42,
    shuffle_buffer: int = 10_000,
    image_size: int = 256,
    world_size: int = 1,
    rank: int = 0,
    exclude: frozenset = frozenset(),
    latent_dir: str | Path | None = None,
):
    """Deterministic WebDataset loader returning (uint8 CHW tensor, list[str] captions, cached [mean, std] or None).

    Samples whose caption hash is in `exclude` (the held-out val set) never reach training.
    """
    import webdataset as wds

    shards = list_blip3o_shards(data_dir, splits)
    assert shards, f"No .tar shards found for splits={splits} under {data_dir}"
    if latent_dir is not None:  # fail here: inside the workers a missing file would only drop samples
        miss = [s for s in shards if not all(p.is_file() for p in latent_paths(latent_dir, s))]
        assert not miss, f"{len(miss)} of {len(shards)} tars have no cached latents, e.g. {miss[:3]}"
    # Pad shard list so every rank/worker gets shards when running small smoke tests
    if len(shards) < max(world_size * max(num_workers, 1), 1):
        reps = (world_size * max(num_workers, 1) + len(shards) - 1) // len(shards)
        shards = (shards * reps)[: world_size * max(num_workers, 1)]

    def _collate(batch):
        imgs = torch.stack([b[0] for b in batch], dim=0)
        caps = [b[1] for b in batch]
        lat = torch.from_numpy(np.stack([b[2] for b in batch])) if latent_dir is not None else None
        return imgs, caps, lat

    def _nodesplit(src):
        return islice(src, rank, None, world_size)  # webdataset passes an iterator, not a list

    raw = (
        wds.WebDataset(
            shards,
            nodesplitter=_nodesplit,
            shardshuffle=min(1000, len(shards)),
            seed=seed + epoch,
            empty_check=False,
        )
        .repeat()
    )
    if latent_dir is not None:
        raw = raw.map(_AttachLatent(latent_dir))  # no handler: errors must stop the run
    ds = (
        raw.shuffle(shuffle_buffer, initial=max(1, shuffle_buffer // 2), seed=seed + epoch)
        .decode("pil", handler=wds.ignore_and_continue)
        .map(partial(_decode_sample, image_size=image_size, exclude=exclude), handler=wds.ignore_and_continue)
        .select(lambda x: x is not None)
    )
    loader = wds.WebLoader(
        ds,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=_collate,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )
    return loader.with_epoch(steps_per_epoch)


class Qwen3TextEncoder:
    """Frozen Qwen/Qwen3-0.6B encoder (bf16, max_length=64, matching RAD App. A.4)."""

    def __init__(
        self,
        device: torch.device,
        model_name: str = QWEN3_MODEL_ID,
        max_length: int = 64,
        dtype: torch.dtype = torch.bfloat16,
    ):
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModel.from_pretrained(model_name, torch_dtype=dtype).to(device).eval()
        self.model.requires_grad_(False)
        self.device = device
        self.max_length = max_length
        self.dim = int(self.model.config.hidden_size)

    @torch.no_grad()
    def __call__(self, captions: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        toks = self.tokenizer(
            list(captions),
            padding="max_length",
            max_length=self.max_length,
            truncation=True,
            return_tensors="pt",
        ).to(self.device)
        out = self.model(**toks, use_cache=False).last_hidden_state
        mask = toks["attention_mask"].bool()
        # Zero padded positions for strict hygiene
        out = out * mask.unsqueeze(-1).to(out.dtype)
        return out, mask


class SDVAEEncoder:
    """Frozen stabilityai/sd-vae-ft-mse encoder/decoder (scale=0.18215, bf16 on CUDA)."""

    def __init__(
        self,
        device: torch.device,
        model_name: str = SDVAE_MODEL_ID,
        dtype: torch.dtype = torch.bfloat16,
    ):
        from diffusers import AutoencoderKL

        self.vae = AutoencoderKL.from_pretrained(model_name, torch_dtype=dtype).to(device, memory_format=torch.channels_last).eval()
        self.vae.requires_grad_(False)
        self.device = device
        self.dtype = dtype

    @torch.no_grad()
    def moments(self, imgs_u8: torch.Tensor) -> torch.Tensor:
        """Unscaled [mean, std] on 8 channels, the content of the latent cache."""
        x = (imgs_u8.to(self.device).float() / 127.5 - 1.0).to(self.dtype, memory_format=torch.channels_last)
        d = self.vae.encode(x).latent_dist
        return torch.cat([d.mean, d.std], dim=1).float()

    @torch.no_grad()
    def encode(self, imgs_u8: torch.Tensor, sample: bool = True) -> torch.Tensor:
        x = (imgs_u8.to(self.device).float() / 127.5 - 1.0).to(self.dtype, memory_format=torch.channels_last)
        dist = self.vae.encode(x).latent_dist
        lat = dist.sample() if sample else dist.mode()
        return lat.float() * SDVAE_SCALE

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> np.ndarray:
        z = (latents.to(device=self.device, dtype=self.dtype) / SDVAE_SCALE)
        imgs = self.vae.decode(z).sample.float()
        imgs = ((imgs + 1.0) * 127.5).clamp(0.0, 255.0).round().to(torch.uint8)
        return imgs.permute(0, 2, 3, 1).contiguous().cpu().numpy()
