#!/usr/bin/env python3
"""1-Stage Online Detached Flow Prior (13.53M AdaLN-ResMLP) with Prior-CFG (+0 SiT NFEs).

Default architecture (exact parity with P17v2 / P19 Stage 2C):
  cls_dim=768, hidden_dim=1024, cond_dim=256, mlp_dim=512, depth=6, num_classes=1000,
  class_dropout_prob=0.1 -> EXACT 13,526,528 parameters.

Subcommands:
  export-c0        Sample deterministic c0 vectors directly from a 1-stage checkpoint's
                   ema_prior (NO Stage 2 training!) at any Prior-CFG scale w >= 1.0.
                   Saves {"c0": ..., "y": ..., "cfg_scale": ..., "step": ..., "prior_cfg": ...}
                   matching eval_unified.py --c0-override verbatim.
  finetune-audit   Optional post-hoc zero-lag check: freeze DINO at a 1-stage checkpoint,
                   fine-tune a copy of ema_prior for +N steps on extracted (c0, y) pairs,
                   and compare val_loss_prior & distribution stats before vs after.
"""
from __future__ import annotations

import argparse
import copy
import gc
import io
import json
import math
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
DEFAULT_PRIOR_CFG: dict[str, Any] = {
    "cls_dim": 768,
    "hidden_dim": 1024,
    "cond_dim": 256,
    "mlp_dim": 512,
    "depth": 6,
    "num_classes": 1000,
    "class_dropout_prob": 0.1,
}
PRIOR_30M_CFG: dict[str, Any] = {
    "cls_dim": 768,
    "hidden_dim": 1024,
    "cond_dim": 256,
    "mlp_dim": 768,
    "depth": 12,
    "num_classes": 1000,
    "class_dropout_prob": 0.1,
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] [online-prior] {msg}", flush=True)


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
        # t is in [0, 1], so these features vary little: under bf16 the gradient of this layer came out 20% too small.
        with torch.autocast(t.device.type, enabled=False):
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
    """6-block AdaLN-ResMLP velocity prior predicting v_c = eps_c - c_0 (13,526,528 params default)."""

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
        self.cls_dim = int(cls_dim)
        self.hidden_dim = int(hidden_dim)
        self.cond_dim = int(cond_dim)
        self.mlp_dim = int(mlp_dim)
        self.depth = int(depth)
        self.num_classes = int(num_classes)
        self.class_dropout_prob = float(class_dropout_prob)

        self.in_proj = nn.Linear(self.cls_dim, self.hidden_dim, bias=True)
        self.t_embedder = SinusoidalTimestepEmbedder(cond_dim=self.cond_dim, freq_dim=self.cond_dim)
        self.y_embedder = nn.Embedding(self.num_classes + 1, self.cond_dim)
        nn.init.normal_(self.y_embedder.weight, std=0.02)

        self.blocks = nn.ModuleList(
            [AdaLNResMLPBlock(hidden_dim=self.hidden_dim, cond_dim=self.cond_dim, mlp_dim=self.mlp_dim) for _ in range(self.depth)]
        )
        self.final_norm = nn.LayerNorm(self.hidden_dim, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(self.cond_dim, 2 * self.hidden_dim, bias=True))
        nn.init.zeros_(self.final_adaLN[1].weight)
        nn.init.zeros_(self.final_adaLN[1].bias)
        self.final_linear = nn.Linear(self.hidden_dim, self.cls_dim, bias=True)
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


def prior_fm_loss(
    prior_mod: nn.Module,
    c0: torch.Tensor,
    y: torch.Tensor,
    k_times: int = 4,
    amp_enabled: bool = True,
) -> torch.Tensor:
    """Detached Flow Matching loss for online prior training (0.000 gradient to DINO/SiT)."""
    k = max(1, int(k_times))
    c0_det = c0.detach().float()
    y_det = y.detach().long()
    if k > 1:
        c0_rep = c0_det.repeat(k, 1)
        y_rep = y_det.repeat(k)
    else:
        c0_rep, y_rep = c0_det, y_det
    s = torch.rand((c0_rep.shape[0],), device=c0_rep.device, dtype=torch.float32)
    eps_c = torch.randn_like(c0_rep)
    c_s = (1.0 - s[:, None]) * c0_rep + s[:, None] * eps_c
    v_tgt = eps_c - c0_rep
    use_amp = bool(amp_enabled and c0_rep.is_cuda)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        v_pred = prior_mod(c_s, s, y_rep)
    return F.mse_loss(v_pred.float(), v_tgt)


@torch.no_grad()
def eval_prior_val_loss(
    model: AdaLNResMLPPrior,
    c0_val: torch.Tensor,
    y_val: torch.Tensor,
    seed: int = 12_345,
    batch_size: int = 512,
    device: torch.device | None = None,
) -> float:
    """Deterministic held-out Flow Matching MSE loss (eval mode, single fixed draw per sample)."""
    dev = device or next(model.parameters()).device
    was_train = model.training
    model.eval()
    N = int(c0_val.shape[0])
    g = torch.Generator().manual_seed(seed)
    s_all = torch.rand((N,), generator=g, dtype=torch.float32)
    eps_all = torch.randn((N, model.cls_dim), generator=g, dtype=torch.float32)
    tot_se = 0.0
    tot_n = 0
    use_amp = dev.type == "cuda"
    for i0 in range(0, N, batch_size):
        i1 = min(i0 + batch_size, N)
        c0b = c0_val[i0:i1].to(dev, dtype=torch.float32)
        yb = y_val[i0:i1].to(dev, dtype=torch.long)
        sb = s_all[i0:i1].to(dev)
        eb = eps_all[i0:i1].to(dev)
        cs = (1.0 - sb[:, None]) * c0b + sb[:, None] * eb
        vt = eb - c0b
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            vp = model(cs, sb, yb)
        se = (vp.float() - vt).pow(2).mean(dim=-1).sum().item()
        tot_se += float(se)
        tot_n += (i1 - i0)
    if was_train:
        model.train()
    return tot_se / max(tot_n, 1)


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
    """Deterministic per-index float64 Euler ODE sampling c_1 -> c_0 with Prior-CFG (+0 SiT NFEs)."""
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
                v = vu + cfg_scale * (vc - vu)
            c = c + dt * v
        out[i0:i1] = c.float().cpu()
    if was_train:
        model.train()
    return out


def dist_stats(c: torch.Tensor, y: torch.Tensor) -> dict[str, Any]:
    cf = c.double()
    y_l = y.long()
    cls = y_l.unique()
    wc_sum = 0.0
    dof = 0
    for k in cls:
        ck = cf[y_l == k]
        if len(ck) >= 2:
            rc = ck - ck.mean(0, keepdim=True)
            wc_sum += float(rc.pow(2).sum().item())
            dof += len(ck) - 1
    tot_var = float((cf - cf.mean(0, keepdim=True)).pow(2).sum().item() / max(len(cf) - 1, 1))
    wc_tr = wc_sum / max(dof, 1)
    return {
        "n": int(len(cf)),
        "rms": round(float(cf.pow(2).mean().sqrt().item()), 5),
        "mEf": round(mean_energy_frac(c), 5),
        "eRank_PR": round(matrix_effective_rank(c), 2),
        "eRank_ent": round(matrix_entropy_erank(c), 2),
        "wc_tr": round(wc_tr, 3),
        "wc_pct": round(100.0 * wc_tr / max(tot_var, 1e-12), 2),
    }


def load_ema_prior_from_ckpt(ckpt_path: Path, dev: torch.device) -> tuple[AdaLNResMLPPrior, dict[str, Any], int]:
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    prior_cfg = dict(ck.get("prior_cfg", DEFAULT_PRIOR_CFG))
    step = int(ck.get("steps", 0))
    prior_sd = ck.get("ema_prior") or ck.get("prior") or ck.get("ema")
    if prior_sd is None:
        raise KeyError(f"No ema_prior/prior weights found in {ckpt_path}")
    model = AdaLNResMLPPrior(**prior_cfg).to(dev).eval().requires_grad_(False)
    model.load_state_dict(strip_sd_keys(prior_sd), strict=True)
    del ck
    gc.collect()
    return model, prior_cfg, step


class JpegOnlyWds(Dataset):
    """Sequential JPEG-only loader over ImageNet-1K WDS shards (for optional finetune-audit)."""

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
def _extract_c0(ckpt_p: Path, data_dir: Path, n_samples: int, bs: int, num_workers: int, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    dino_early, repa_tail, vreg_tail, dm, ds = build_dino_stack(dev)
    ck = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
    vreg_tail.load_state_dict(strip_sd_keys(ck["vreg_tail"]), strict=True)
    vreg_tail.eval().requires_grad_(False)
    del ck
    gc.collect()
    items = _select_items(data_dir, n_samples, seed=0)
    loader = DataLoader(
        JpegOnlyWds(data_dir, items, cache=8), batch_size=bs, shuffle=False,
        num_workers=num_workers, pin_memory=(dev.type == "cuda"), persistent_workers=(num_workers > 0),
    )
    c0_out = torch.empty((len(items), 768), dtype=torch.float16)
    y_out = torch.empty((len(items),), dtype=torch.int64)
    seen = 0
    for img, yb in loader:
        bsz = img.shape[0]
        inp = (img.to(dev, non_blocking=True).float() / 255.0 - dm) / ds
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            h7 = dino_early(inp)
            rf, _ = repa_tail(h7)
            u_c, _ = vreg_tail(h7)
        mu_f, _, _ = apply_reference_rms_constraint(u_c.float(), rf.float(), eps=1e-6)
        c0_out[seen:seen + bsz] = mu_f.to(torch.float16).cpu()
        y_out[seen:seen + bsz] = yb.to(torch.int64)
        seen += bsz
    del dino_early, repa_tail, vreg_tail
    torch.cuda.empty_cache()
    return c0_out, y_out


def cmd_export_c0(a: argparse.Namespace) -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, prior_cfg, step = load_ema_prior_from_ckpt(Path(a.ckpt), dev)
    n_params = sum(p.numel() for p in model.parameters())
    y = torch.arange(a.n, dtype=torch.long) % 1000
    t0 = time.time()
    c0_gen = sample_prior_euler(
        model, y, n_steps=a.n_steps, cfg_scale=a.cfg_scale, seed=a.seed, batch_size=a.batch_size, device=dev
    )
    gen_s = round(time.time() - t0, 2)
    out_p = Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "c0": c0_gen,
            "y": y,
            "cfg_scale": float(a.cfg_scale),
            "n_steps": int(a.n_steps),
            "seed": int(a.seed),
            "step": step,
            "prior_cfg": prior_cfg,
            "n_params": n_params,
        },
        out_p,
    )
    log(f"Exported {a.n} c0 (w={a.cfg_scale:g}, steps={a.n_steps}, {gen_s}s) -> {out_p}")

    if a.audit_out:
        audit: dict[str, Any] = {
            "step": step,
            "n_params": n_params,
            "prior_cfg": prior_cfg,
            "cfg_scale": float(a.cfg_scale),
            "n_steps": int(a.n_steps),
            "gen_seconds": gen_s,
            "c0_gen": dist_stats(c0_gen, y),
        }
        if a.audit_real and Path(a.audit_real).is_file():
            blob_r = torch.load(a.audit_real, map_location="cpu", weights_only=True)
            c0_r = blob_r["c0"].float()
            y_r = blob_r.get("y", torch.arange(len(c0_r), dtype=torch.long) % 1000).long()
            audit["c0_real"] = dist_stats(c0_r, y_r)
            audit["val_loss_prior"] = round(eval_prior_val_loss(model, c0_r, y_r, device=dev), 6)
        audit_p = Path(a.audit_out)
        audit_p.parent.mkdir(parents=True, exist_ok=True)
        audit_p.write_text(json.dumps(audit, indent=2))
        log(f"Wrote audit -> {audit_p} | {json.dumps(audit)}")


def cmd_finetune_audit(a: argparse.Namespace) -> None:
    """Zero-lag check: fine-tune a copy of ema_prior on frozen DINO from a 1-stage checkpoint."""
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ema_before, prior_cfg, step = load_ema_prior_from_ckpt(Path(a.ckpt), dev)
    c0_all, y_all = _extract_c0(Path(a.ckpt), Path(a.data_dir), a.n_extract, a.extract_bs, a.num_workers, dev)

    c0_real_val = y_real_val = None
    if a.audit_real and Path(a.audit_real).is_file():
        br = torch.load(a.audit_real, map_location="cpu", weights_only=True)
        c0_real_val = br["c0"].float()
        y_real_val = br.get("y", torch.arange(len(c0_real_val), dtype=torch.long) % 1000).long()
    else:
        c0_real_val = c0_all[:min(10_000, len(c0_all))].float()
        y_real_val = y_all[:min(10_000, len(y_all))]

    val_before = eval_prior_val_loss(ema_before, c0_real_val, y_real_val, device=dev)
    y_10k = torch.arange(min(10_000, len(c0_real_val)), dtype=torch.long) % 1000
    gen_before = sample_prior_euler(ema_before, y_10k, n_steps=50, cfg_scale=1.0, device=dev)

    model = copy.deepcopy(ema_before).train().requires_grad_(True)
    ema_after = copy.deepcopy(ema_before).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd, fused=(dev.type == "cuda"))
    c0_gpu, y_gpu = c0_all.to(dev), y_all.to(dev)
    raw_p, ema_p = list(model.parameters()), list(ema_after.parameters())
    for st in range(1, a.steps + 1):
        idx = torch.randint(0, len(c0_gpu), (a.batch_size,), device=dev)
        opt.zero_grad(set_to_none=True)
        loss = prior_fm_loss(model, c0_gpu[idx], y_gpu[idx], k_times=1, amp_enabled=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(raw_p, 1.0)
        opt.step()
        with torch.no_grad():
            torch._foreach_mul_(ema_p, a.ema_decay)
            torch._foreach_add_(ema_p, [p.detach() for p in raw_p], alpha=1.0 - a.ema_decay)
        if st % max(1, a.steps // 5) == 0 or st == a.steps:
            log(f"  [ft-audit] st={st}/{a.steps} loss={float(loss.item()):.5f}")

    val_after = eval_prior_val_loss(ema_after, c0_real_val, y_real_val, device=dev)
    gen_after = sample_prior_euler(ema_after, y_10k, n_steps=50, cfg_scale=1.0, device=dev)
    report = {
        "step": step,
        "ft_steps": a.steps,
        "n_extract": len(c0_all),
        "val_loss_before": round(val_before, 6),
        "val_loss_after": round(val_after, 6),
        "delta_val_loss": round(val_after - val_before, 6),
        "gen_before": dist_stats(gen_before, y_10k),
        "gen_after": dist_stats(gen_after, y_10k),
    }
    (out_dir / "zero_lag_audit.json").write_text(json.dumps(report, indent=2))
    torch.save({"c0": gen_after, "y": y_10k, "step": step, "ft_steps": a.steps}, out_dir / "c0_gen_after_ft.pt")
    log(f"ZERO-LAG AUDIT -> {json.dumps(report)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export-c0")
    p_exp.add_argument("--ckpt", required=True)
    p_exp.add_argument("--out", required=True)
    p_exp.add_argument("--n", type=int, default=10_000)
    p_exp.add_argument("--cfg-scale", type=float, default=1.0)
    p_exp.add_argument("--n-steps", type=int, default=50)
    p_exp.add_argument("--seed", type=int, default=STAGE2C_GEN_SEED)
    p_exp.add_argument("--batch-size", type=int, default=2048)
    p_exp.add_argument("--audit-real", default="")
    p_exp.add_argument("--audit-out", default="")
    p_exp.set_defaults(fn=cmd_export_c0)

    p_ft = sub.add_parser("finetune-audit")
    p_ft.add_argument("--ckpt", required=True)
    p_ft.add_argument("--data-dir", required=True)
    p_ft.add_argument("--out-dir", required=True)
    p_ft.add_argument("--audit-real", default="")
    p_ft.add_argument("--n-extract", type=int, default=200_000)
    p_ft.add_argument("--steps", type=int, default=5_000)
    p_ft.add_argument("--batch-size", type=int, default=1024)
    p_ft.add_argument("--extract-bs", type=int, default=512)
    p_ft.add_argument("--lr", type=float, default=3e-4)
    p_ft.add_argument("--wd", type=float, default=1e-4)
    p_ft.add_argument("--ema-decay", type=float, default=0.999)
    p_ft.add_argument("--num-workers", type=int, default=4)
    p_ft.set_defaults(fn=cmd_finetune_audit)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
