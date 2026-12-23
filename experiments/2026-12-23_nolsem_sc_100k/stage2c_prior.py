#!/usr/bin/env python3
"""Stage 2C — Standalone 10M c0 | y Flow Prior (100% Offline, ZERO L_sem in DINO & SiT).

Pipeline:
  1. Extract & cache N (default 500,000) (c0, y) fp16 pairs from $DATA_DIR (in1k_wds)
     using the run's frozen Stage 1 evolved DINO + exact per-sample SC.
  2. Train a 6-block AdaLN-ResMLP velocity prior (~13.53M params) fully in VRAM with
     Flow Matching (MSE(v_pred, eps_c - c_0)), bs=1024, 30,000 steps, AdamW(lr=3e-4->1e-5),
     EMA=0.999, bf16 (< 90s on A100/H100).
  3. Generate deterministic c0_gen_10k.pt (10,000 x 768, y = idx % 1000, 50 Euler steps)
     and optionally c0_gen_50k.pt (50,000 x 768, y = idx % 1000) for eval_unified.py.
  4. Audit c0_gen vs c0_real (RMS, mEf, eRank_PR, eRank_ent, WC%) -> stage2c_dist_audit.json.
"""
from __future__ import annotations

import argparse
import csv
import gc
import io
import json
import math
import os
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import PIL.Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from models_fast import (
    apply_reference_rms_constraint,
    build_dino_stack,
    matrix_effective_rank,
    matrix_entropy_erank,
    mean_energy_frac,
    strip_sd_keys,
)

NULL_LABEL = 1000
STAGE2C_GEN_SEED = 3_234_567


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] [stage2c] {msg}", flush=True)


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale) + shift


class SinusoidalTimestepEmbedder(nn.Module):
    def __init__(self, cond_dim: int = 256, freq_dim: int = 256, max_period: int = 10_000):
        super().__init__()
        self.freq_dim = freq_dim
        self.max_period = max_period
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, cond_dim, bias=True),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim, bias=True),
        )
        nn.init.normal_(self.mlp[0].weight, std=0.02)
        nn.init.zeros_(self.mlp[0].bias)
        nn.init.normal_(self.mlp[2].weight, std=0.02)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(self.max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / float(half)
        )
        args = t.float()[:, None] * freqs[None, :]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.freq_dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


class AdaLNResMLPBlock(nn.Module):
    def __init__(self, hidden_dim: int = 1024, cond_dim: int = 256, mlp_dim: int = 512):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 3 * hidden_dim, bias=True))
        nn.init.zeros_(self.adaLN[1].weight)
        nn.init.zeros_(self.adaLN[1].bias)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_dim, bias=True),
            nn.SiLU(),
            nn.Linear(mlp_dim, hidden_dim, bias=True),
        )

    def forward(self, h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.adaLN(cond).chunk(3, dim=-1)
        return h + gate * self.mlp(_modulate(self.norm(h), shift, scale))


class AdaLNResMLPPrior(nn.Module):
    """6-block AdaLN-ResMLP velocity prior predicting v_c = eps_c - c_0 (~13.53M params)."""

    def __init__(
        self,
        cls_dim: int = 768,
        hidden_dim: int = 1024,
        cond_dim: int = 256,
        mlp_dim: int = 512,
        depth: int = 6,
        num_classes: int = 1000,
        class_dropout_prob: float = 0.1,
    ):
        super().__init__()
        self.cls_dim = cls_dim
        self.hidden_dim = hidden_dim
        self.cond_dim = cond_dim
        self.mlp_dim = mlp_dim
        self.depth = depth
        self.num_classes = num_classes
        self.class_dropout_prob = class_dropout_prob

        self.in_proj = nn.Linear(cls_dim, hidden_dim, bias=True)
        self.t_embedder = SinusoidalTimestepEmbedder(cond_dim=cond_dim, freq_dim=cond_dim)
        self.y_embedder = nn.Embedding(num_classes + 1, cond_dim)
        nn.init.normal_(self.y_embedder.weight, std=0.02)

        self.blocks = nn.ModuleList(
            [AdaLNResMLPBlock(hidden_dim=hidden_dim, cond_dim=cond_dim, mlp_dim=mlp_dim) for _ in range(depth)]
        )
        self.final_norm = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 2 * hidden_dim, bias=True))
        nn.init.zeros_(self.final_adaLN[1].weight)
        nn.init.zeros_(self.final_adaLN[1].bias)
        self.final_linear = nn.Linear(hidden_dim, cls_dim, bias=True)
        nn.init.zeros_(self.final_linear.weight)
        nn.init.zeros_(self.final_linear.bias)

    def forward(self, c_t: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.training and self.class_dropout_prob > 0.0:
            drop_mask = torch.rand(y.shape, device=y.device) < self.class_dropout_prob
            y_in = torch.where(drop_mask, torch.full_like(y, self.num_classes), y)
        else:
            y_in = y
        cond = self.t_embedder(t) + self.y_embedder(y_in)
        h = self.in_proj(c_t)
        for blk in self.blocks:
            h = blk(h, cond)
        shift, scale = self.final_adaLN(cond).chunk(2, dim=-1)
        return self.final_linear(_modulate(self.final_norm(h), shift, scale))


@torch.no_grad()
def sample_prior_euler(
    model: AdaLNResMLPPrior,
    y: torch.Tensor,
    n_steps: int = 50,
    cfg_scale: float = 1.0,
    seed: int = STAGE2C_GEN_SEED,
    batch_size: int = 2048,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Deterministic per-index Euler sampling c_1 (noise) -> c_0 (clean) for exact y ordering."""
    dev = device or next(model.parameters()).device
    was_train = model.training
    model.eval()
    N = int(y.shape[0])
    out = torch.empty((N, model.cls_dim), dtype=torch.float32)
    t_grid = torch.linspace(1.0, 0.0, n_steps + 1, dtype=torch.float64).tolist()
    for i0 in range(0, N, batch_size):
        i1 = min(i0 + batch_size, N)
        bsz = i1 - i0
        c = torch.stack([
            torch.randn((model.cls_dim,), generator=torch.Generator().manual_seed(seed + idx))
            for idx in range(i0, i1)
        ]).to(dev, dtype=torch.float64)
        yb = y[i0:i1].to(dev, dtype=torch.long)
        for k in range(n_steps):
            tk, tkn = t_grid[k], t_grid[k + 1]
            dt = tkn - tk
            tv = torch.full((bsz,), tk, device=dev, dtype=torch.float32)
            if abs(cfg_scale - 1.0) < 1e-8:
                v = model(c.float(), tv, yb).double()
            else:
                yn = torch.full_like(yb, model.num_classes)
                vc = model(c.float(), tv, yb).double()
                vu = model(c.float(), tv, yn).double()
                v = vc + (cfg_scale - 1.0) * (vc - vu)
            c = c + dt * v
        out[i0:i1] = c.float().cpu()
    if was_train:
        model.train()
    return out


class JpegOnlyWds(Dataset):
    """Fast sequential JPEG-only loader over ImageNet-1K WDS shards (skips latents)."""

    def __init__(self, root: Path, items: list[tuple[int, int, int, bool]], cache: int = 8):
        self.root = Path(root)
        self.items = items
        self.cache_size = cache
        self._cache: OrderedDict[int, dict[str, Any]] = OrderedDict()

    def __len__(self) -> int:
        return len(self.items)

    def _shard(self, sid: int) -> dict[str, Any]:
        hit = self._cache.get(sid)
        if hit is not None:
            self._cache.move_to_end(sid)
            return hit
        d = self.root / "shards" / f"{sid:04d}"
        hit = {"off": np.load(d / "off.npy"), "jpg": np.memmap(d / "jpg.bin", dtype=np.uint8, mode="r")}
        self._cache[sid] = hit
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return hit

    def __getitem__(self, i: int):
        sid, pos, lbl, flip = self.items[i]
        sh = self._shard(sid)
        a, b = int(sh["off"][pos]), int(sh["off"][pos + 1])
        with PIL.Image.open(io.BytesIO(sh["jpg"][a:b].tobytes())) as im:
            rgb = im.convert("RGB")
            if rgb.size != (224, 224):
                rgb = rgb.resize((224, 224), PIL.Image.BICUBIC)
            arr = np.asarray(rgb, dtype=np.uint8)
        if flip:
            arr = arr[:, ::-1]
        return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))), lbl


def _select_items(data_dir: Path, n_samples: int, seed: int) -> list[tuple[int, int, int, bool]]:
    index = np.load(data_dir / "index.npy")
    labels = np.load(data_dir / "labels.npy")
    rng = np.random.default_rng(seed)
    n = min(n_samples, len(labels))
    perm = rng.choice(len(labels), size=n, replace=False)
    flips = rng.random(n) < 0.5
    items = [(int(index[i][0]), int(index[i][1]), int(labels[i]), bool(fl)) for i, fl in zip(perm.tolist(), flips.tolist())]
    items.sort(key=lambda t: (t[0], t[1]))
    return items


@torch.no_grad()
def extract_c0_cache(s1_ckpt: Path, data_dir: Path, n_samples: int, bs: int, num_workers: int, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    t0 = time.time()
    dino_early, repa_tail, vreg_tail, dm, ds = build_dino_stack(dev)
    ck = torch.load(str(s1_ckpt), map_location="cpu", weights_only=False)
    vreg_tail.load_state_dict(strip_sd_keys(ck["vreg_tail"]), strict=True)
    vreg_tail.eval().requires_grad_(False)
    del ck
    gc.collect()

    items = _select_items(data_dir, n_samples, seed=0)
    ds_w = JpegOnlyWds(data_dir, items, cache=8)
    loader = DataLoader(
        ds_w, batch_size=bs, shuffle=False, num_workers=num_workers,
        pin_memory=(dev.type == "cuda"), persistent_workers=(num_workers > 0),
        prefetch_factor=(4 if num_workers > 0 else None),
    )
    n_tot = len(items)
    c0_out = torch.empty((n_tot, 768), dtype=torch.float16)
    y_out = torch.empty((n_tot,), dtype=torch.int64)
    seen = 0
    max_diff = 0.0
    for b_idx, (img, yb) in enumerate(loader):
        bsz = img.shape[0]
        inp = (img.to(dev, non_blocking=True).float() / 255.0 - dm) / ds
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h7 = dino_early(inp)
            rf, _ = repa_tail(h7)
            u_c, _ = vreg_tail(h7)
        mu_f, _, rms_ref = apply_reference_rms_constraint(u_c.float(), rf.float(), eps=1e-6)
        rms_sc = mu_f.pow(2).mean(-1).sqrt()
        max_diff = max(max_diff, float((rms_sc - rms_ref).abs().max().item()))
        c0_out[seen:seen + bsz] = mu_f.to(torch.float16).cpu()
        y_out[seen:seen + bsz] = yb.to(torch.int64)
        seen += bsz
        if (b_idx + 1) % 100 == 0 or seen == n_tot:
            log(f"  extract {seen:,}/{n_tot:,} ({seen / max(time.time() - t0, 1e-6):.0f} img/s)")
    assert seen == n_tot
    del dino_early, repa_tail, vreg_tail
    torch.cuda.empty_cache()
    stats = {
        "n_samples": seen,
        "global_rms": round(float(c0_out.float().pow(2).mean().sqrt().item()), 5),
        "sc_to_froz_rms_max_diff": round(max_diff, 7),
        "extract_s": round(time.time() - t0, 1),
    }
    return c0_out, y_out, stats


def dist_stats(c: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
    cf = c.double()
    cls = y.unique()
    wc_sum = 0.0
    dof = 0
    for k in cls:
        ck = cf[y == k]
        if len(ck) >= 2:
            rc = ck - ck.mean(0, keepdim=True)
            wc_sum += float(rc.pow(2).sum().item())
            dof += len(ck) - 1
    tot_var = float((cf - cf.mean(0, keepdim=True)).pow(2).sum().item() / max(len(cf) - 1, 1))
    wc_tr = wc_sum / max(dof, 1)
    return {
        "rms": round(float(cf.pow(2).mean().sqrt().item()), 4),
        "mEf": round(mean_energy_frac(c), 5),
        "eRank_PR": round(matrix_effective_rank(c), 2),
        "eRank_ent": round(matrix_entropy_erank(c), 2),
        "wc_tr": round(wc_tr, 3),
        "wc_pct": round(100.0 * wc_tr / max(tot_var, 1e-12), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1-ckpt", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-extract", type=int, default=500_000)
    ap.add_argument("--steps", type=int, default=30_000)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--extract-bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--eta-min", type=float, default=1e-5)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--euler-steps", type=int, default=50)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--gen-50k", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if a.smoke:
        a.n_extract = min(a.n_extract, 2_048)
        a.steps = min(a.steps, 100)
        a.batch_size = min(a.batch_size, 256)

    cache_p = out_dir / "c0_cache_fp16.pt"
    if cache_p.is_file():
        log(f"Loading cached (c0, y) from {cache_p}")
        blob = torch.load(str(cache_p), map_location="cpu", weights_only=True)
        c0_all, y_all, ext_stats = blob["c0"], blob["y"], blob.get("stats", {})
    else:
        c0_all, y_all, ext_stats = extract_c0_cache(Path(a.stage1_ckpt), Path(a.data_dir), a.n_extract, a.extract_bs, a.num_workers, dev)
        torch.save({"c0": c0_all, "y": y_all, "stats": ext_stats}, cache_p)

    # Train AdaLNResMLPPrior fully in VRAM
    torch.manual_seed(a.seed)
    cfg = dict(cls_dim=768, hidden_dim=1024, cond_dim=256, mlp_dim=512, depth=6, num_classes=1000, class_dropout_prob=0.1)
    model = AdaLNResMLPPrior(**cfg).to(dev).train()
    ema_model = AdaLNResMLPPrior(**cfg).to(dev).eval().requires_grad_(False)
    ema_model.load_state_dict(model.state_dict(), strict=True)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"Training AdaLNResMLPPrior ({n_params/1e6:.2f}M params) steps={a.steps} bs={a.batch_size}")

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, fused=(dev.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps, eta_min=a.eta_min)
    fwd = model
    if (not a.no_compile) and dev.type == "cuda":
        try:
            fwd = torch.compile(model)
        except Exception as e:
            log(f"compile skipped ({e})")

    c0_gpu = c0_all.to(dev)
    y_gpu = y_all.to(dev)
    n_data = len(c0_gpu)
    ema_p = list(ema_model.parameters())
    raw_p = list(model.parameters())

    t0 = time.time()
    log_csv = out_dir / "stage2c_train_log.csv"
    with open(log_csv, "w", newline="") as f:
        csv.writer(f).writerow(["step", "loss", "lr", "steps_per_sec", "elapsed_s"])
    for st in range(1, a.steps + 1):
        idx = torch.randint(0, n_data, (a.batch_size,), device=dev)
        c0 = c0_gpu[idx].float()
        yb = y_gpu[idx]
        t = torch.rand((a.batch_size,), device=dev, dtype=torch.float32)
        eps = torch.randn_like(c0)
        ct = (1.0 - t[:, None]) * c0 + t[:, None] * eps
        vt = eps - c0
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            vp = fwd(ct, t, yb)
        loss = ((vp.float() - vt) ** 2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(raw_p, 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            torch._foreach_mul_(ema_p, a.ema_decay)
            torch._foreach_add_(ema_p, [p.detach() for p in raw_p], alpha=1.0 - a.ema_decay)
        if st % max(1, a.steps // 15) == 0 or st == a.steps:
            el = time.time() - t0
            log(f"  step {st:>6d}/{a.steps} loss={float(loss.item()):.5f} lr={sched.get_last_lr()[0]:.2e} {st/el:.1f} it/s")
            with open(log_csv, "a", newline="") as f:
                csv.writer(f).writerow([st, round(float(loss.item()), 5), round(sched.get_last_lr()[0], 7), round(st / el, 2), round(el, 1)])

    ckpt_p = out_dir / "stage2c_prior.pt"
    torch.save({"cfg": cfg, "model": {k: v.cpu() for k, v in model.state_dict().items()}, "ema": {k: v.cpu() for k, v in ema_model.state_dict().items()}, "steps": a.steps, "extract_stats": ext_stats}, ckpt_p)

    # Sample c0_gen_10k.pt (and optionally 50k) matching eval_unified.py y = idx % 1000
    n_gen = 200 if a.smoke else 10_000
    y_10k = torch.arange(n_gen, dtype=torch.long) % 1000
    c0_gen_10k = sample_prior_euler(ema_model, y_10k, n_steps=a.euler_steps, seed=STAGE2C_GEN_SEED, device=dev)
    torch.save({"c0": c0_gen_10k, "y": y_10k, "euler_steps": a.euler_steps, "seed": STAGE2C_GEN_SEED}, out_dir / "c0_gen_10k.pt")

    if a.gen_50k and not a.smoke:
        y_50k = torch.arange(50_000, dtype=torch.long) % 1000
        c0_gen_50k = sample_prior_euler(ema_model, y_50k, n_steps=a.euler_steps, seed=STAGE2C_GEN_SEED, device=dev)
        torch.save({"c0": c0_gen_50k, "y": y_50k, "euler_steps": a.euler_steps, "seed": STAGE2C_GEN_SEED}, out_dir / "c0_gen_50k.pt")

    # Audit distribution vs real cached subset
    n_ref = min(10_000, len(c0_all))
    audit = {
        "extract": ext_stats,
        "train_seconds": round(time.time() - t0, 1),
        "n_params": n_params,
        "c0_real": dist_stats(c0_all[:n_ref].float(), y_all[:n_ref]),
        "c0_gen_10k": dist_stats(c0_gen_10k, y_10k),
    }
    (out_dir / "stage2c_dist_audit.json").write_text(json.dumps(audit, indent=2))
    log(f"DONE -> {out_dir} | audit={json.dumps(audit)}")


if __name__ == "__main__":
    main()
