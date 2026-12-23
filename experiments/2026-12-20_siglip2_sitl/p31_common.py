"""P3.1 shared helpers: checkpoint loading (SiT raw/EMA + adaptive DINO tail), frozen DINO stack, eval assets,
per-index noise identical to the historical P2.2 protocol, velocity adapters, ADM evaluation, semantic statistics.
All code paths reuse the ORIGINAL P2.2 classes (REGSiT, DINOEarlyTrunk, DINOFrozenTail, VariationalDINOTail)."""
from __future__ import annotations

import copy
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from common import build_model, infer_sit_size  # noqa: E402
from encoders import MATCH_SCALE, SPECS, FrozenPatchTeacher, load_encoder, preprocess  # noqa: E402
from train_reg_vreg import (  # noqa: E402
    CLS_NOISE_SEED, NOISE_SEED, SD_VAE_DEC_REPO, SD_VAE_DEC_REV, SD_VAE_SCALE,
    DINOEarlyTrunk, DINOFrozenTail, VariationalDINOTail, load_timm_dinov2_b14, strip_sd_keys,
)

NULL_CLASS = 1000  # REPA/REG label-dropout token (class_dropout_prob=0.1, use_cfg=True)
SCREEN_START, SCREEN_N = 10_000, 2_000      # disjoint validation set (class-balanced, idx % 1000)
CONFIRM_START = 0                            # confirmatory set idx 0..N-1


def log(msg: str) -> None:
    import time
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------- checkpoints
def load_ckpt(path: str | Path) -> dict:
    return torch.load(str(path), map_location="cpu", weights_only=False)


def build_sit(repa_dir: str, sd: dict, dev: str = "cuda"):
    sd = strip_sd_keys(sd)
    m = build_model(repa_dir, device=dev, size=infer_sit_size(sd))
    m.load_state_dict(sd, strict=True)
    return m.eval().requires_grad_(False)


class EncoderStack:
    """Frozen trunk (blocks 0..7), frozen tail and the checkpoint's adaptive tail of the semantic encoder, plus the REPA teacher.

    "frozen" / "adaptive" tokens are the semantic endpoints the model is trained on: CLS for DINOv2, MAP-head output times the run's
    fixed sem_scale for SigLIP2."""

    def __init__(self, dev: str = "cuda", vreg_sd: dict | None = None, num_unfrozen: int = 4, sem: str = "dinov2",
                 sem_scale: float = 1.0, teacher: str | None = None):
        self.sem, self.size, self.sem_scale, self.dev = sem, int(SPECS[sem]["size"]), float(sem_scale), dev
        self.teacher_name = teacher or sem
        if sem == "dinov2":
            full, self.mean, self.std = load_timm_dinov2_b14(torch.device(dev))
        else:
            full, self.mean, self.std = load_encoder(sem, torch.device(dev))
        pool = full.attn_pool if sem == "siglip2" else None
        split = self.split = 12 - num_unfrozen
        self.repa_tail = DINOFrozenTail([copy.deepcopy(full.blocks[i]) for i in range(split, 12)], copy.deepcopy(full.norm),
                                        attn_pool=copy.deepcopy(pool), sem_scale=sem_scale).to(dev).eval().requires_grad_(False)
        self.vreg_tail = None
        if vreg_sd is not None:
            vt = VariationalDINOTail([copy.deepcopy(full.blocks[i]) for i in range(split, 12)], copy.deepcopy(full.norm), 768, 0.1,
                                     attn_pool=copy.deepcopy(pool), sem_scale=sem_scale).to(dev).eval()
            vt.load_state_dict(strip_sd_keys(vreg_sd), strict=True)
            for p in vt.parameters():
                p.requires_grad = False
            self.vreg_tail = vt
        self.early = DINOEarlyTrunk(full, split_idx=split).to(dev).eval().requires_grad_(False)
        self.teacher = None
        if self.teacher_name != sem:
            t, self.t_mean, self.t_std = load_encoder(self.teacher_name, torch.device(dev))
            self.teacher = FrozenPatchTeacher(t, SPECS[self.teacher_name]["prefix"]).to(dev).eval().requires_grad_(False)

    @classmethod
    def from_ckpt(cls, ck: dict, dev: str = "cuda", teacher: bool = False) -> "EncoderStack":
        c = ck.get("cfg", {}) or {}
        sem = c.get("sem_encoder", "dinov2")
        return cls(dev, ck.get("vreg_tail"), int(c.get("num_unfrozen", 4)), sem, float(c.get("sem_scale_value", 1.0)),
                   c.get("repa_teacher", sem) if teacher else None)

    def rgb_cache(self, eval_dir: str | Path, which: str = "val_2048") -> torch.Tensor:
        """Decoded evaluation images at this encoder's own input size (written by the trainer / prepare_caches)."""
        return torch.load(Path(eval_dir) / f"{which}_rgb{self.size}_u8.pt", map_location="cpu", weights_only=True)

    def prep(self, u8_nhwc_256) -> torch.Tensor:
        """Generated uint8 NHWC 256 px -> NCHW uint8 at the encoder's input size."""
        return u8_256_to_224(u8_nhwc_256) if self.size == 224 else torch.as_tensor(np.asarray(u8_nhwc_256)).permute(0, 3, 1, 2)

    @torch.no_grad()
    def h7(self, u8: torch.Tensor) -> torch.Tensor:
        x = preprocess(u8.to(self.dev), self.mean, self.std, self.size)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.early(x)

    @torch.no_grad()
    def teacher_patches(self, u8: torch.Tensor, h7: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if self.teacher is None:
                return self.repa_tail(h7)[1].float()
            return self.teacher(preprocess(u8.to(self.dev), self.t_mean, self.t_std, int(SPECS[self.teacher_name]["size"]))).float()

    @torch.no_grad()
    def encode(self, u8: torch.Tensor, bs: int = 128) -> dict[str, torch.Tensor]:
        """Frozen semantic token and adaptive endpoint mu (if the checkpoint has an adaptive tail)."""
        outs = {"frozen": [], "adaptive": []}
        for i in range(0, len(u8), bs):
            h = self.h7(u8[i:i + bs])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                r, _ = self.repa_tail(h)
                outs["frozen"].append(r.float().cpu())
                if self.vreg_tail is not None:
                    mu, _, _ = self.vreg_tail(h)
                    outs["adaptive"].append(mu.float().cpu())
        return {k: torch.cat(v) for k, v in outs.items() if v}


def u8_256_to_224(u8_nhwc: np.ndarray | torch.Tensor) -> torch.Tensor:
    """Generated uint8 NHWC 256px -> NCHW uint8 224px (bicubic), matching the trainer's RGB224 caches."""
    t = torch.as_tensor(np.asarray(u8_nhwc)).permute(0, 3, 1, 2).float() / 255.0
    t = F.interpolate(t, size=(224, 224), mode="bicubic", align_corners=False).clamp(0, 1)
    return (t * 255.0).round().to(torch.uint8)


# ----------------------------------------------------------------------------- noise / labels
def per_index_noise(idx: np.ndarray, shape: tuple[int, ...], seed: int) -> torch.Tensor:
    return torch.stack([torch.randn(shape, generator=torch.Generator().manual_seed(seed + int(i))) for i in idx])


def labels_for(idx: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(np.asarray(idx) % 1000, dtype=torch.long)


# ----------------------------------------------------------------------------- velocity adapter
class Velocity:
    """REGSiT velocity with exact call counting. cfg>1 doubles the batch (cond + null label) inside the guidance
    interval [g_low, g_high] (time convention t=1 noise); each half counts as one denoiser evaluation."""

    def __init__(self, model, cfg: float = 1.0, g_low: float = 0.0, g_high: float = 1.0):
        self.model, self.cfg, self.g_low, self.g_high = model, float(cfg), float(g_low), float(g_high)
        self.calls = 0          # solver-level velocity queries
        self.net_evals = 0      # per-sample denoiser evaluations (cond + uncond)
        self.batch_passes = 0

    def reset(self):
        self.calls = self.net_evals = self.batch_passes = 0

    @torch.no_grad()
    def __call__(self, x: torch.Tensor, t: float, y: torch.Tensor, c: torch.Tensor):
        self.calls += 1
        B = x.shape[0]
        tt = torch.full((B,), float(t), device=x.device)
        use_cfg = self.cfg != 1.0 and (self.g_low <= t <= self.g_high)
        if use_cfg:
            xx, cc = torch.cat([x, x]), torch.cat([c, c])
            yy = torch.cat([y, torch.full_like(y, NULL_CLASS)])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                vz, vc, _ = self.model(xx.float(), torch.cat([tt, tt]), yy, cls_token=cc.float(), return_proj=False)
            vz, vc = vz.double(), vc.double()
            vz = vz[B:] + self.cfg * (vz[:B] - vz[B:])
            vc = vc[B:] + self.cfg * (vc[:B] - vc[B:])
            self.net_evals += 2
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                vz, vc, _ = self.model(x.float(), tt, y, cls_token=c.float(), return_proj=False)
            vz, vc = vz.double(), vc.double()
            self.net_evals += 1
        self.batch_passes += 1
        return vz, vc


# ----------------------------------------------------------------------------- solvers (alpha = 1 native)
def lam(t: float) -> float:
    return math.log((1.0 - t) / t)


@torch.no_grad()
def euler(vel: Velocity, x: torch.Tensor, c: torch.Tensor, y: torch.Tensor, nfe: int, record: bool = False):
    """Historical P2.2 Euler ODE: linspace(1,0,nfe+1), float64 state, one velocity query per step."""
    x, c = x.double().clone(), c.double().clone()
    ts = torch.linspace(1.0, 0.0, nfe + 1, dtype=torch.float64).tolist()
    traj = [] if record else None
    for t, tn in zip(ts[:-1], ts[1:]):
        vz, vc = vel(x, t, y, c)
        if record:
            traj.append({"t": t, "x": x.float().cpu(), "c": c.float().cpu(), "vz": vz.float().cpu(), "vc": vc.float().cpu()})
        x = x + (tn - t) * vz
        c = c + (tn - t) * vc
    return x, c, traj


@torch.no_grad()
def euler_async(vel: Velocity, x: torch.Tensor, c: torch.Tensor, y: torch.Tensor, nfe: int, alpha: float):
    """P2.11 asynchronous Euler: uniform t_x, t_c = phi_alpha(t_x); the network is conditioned on t_x (its only time input)."""
    import p211_phase_a_interventions as p211
    ad = p211.CountingAdapter(lambda xx, tx, tc, yy, cc: vel(xx, tx, yy, cc))
    xf, cf, _ = p211.euler_async_sample(ad, x, c, y, nfe=nfe, alpha=alpha)
    return xf, cf


@torch.no_grad()
def unipc2(vel: Velocity, x: torch.Tensor, c: torch.Tensor, y: torch.Tensor, nfe: int, record: bool = False, alpha: float = 1.0):
    """Coupled UniPC-2 (bh2, data-prediction, predictor-only on the final step) under the linear path
    alpha_t = 1-t, sigma_t = t, lambda = log((1-t)/t). Uses the verified P2.11 implementation (alpha=1)."""
    import p211_phase_a_interventions as p211

    class _A(p211.CountingAdapter):
        pass

    def vf(xx, tx, tc, yy, cc):
        return vel(xx, tx, yy, cc)

    ad = _A(vf)
    traj = [] if record else None
    xf, cf, tr = p211.unipc2_coupled_sample(ad, x, c, y, nfe=nfe, alpha=alpha, record_traj=record)
    assert ad.calls == nfe, f"UniPC-2 issued {ad.calls} velocity calls for nominal NFE {nfe}"
    return xf.double(), cf.double(), tr


@torch.no_grad()
def sde250(vel: Velocity, reg_sampler, x: torch.Tensor, c: torch.Tensor, y: torch.Tensor, seed: int):
    """Official REG euler_maruyama_sampler, 250 steps, CFG via the sampler's own mechanism when vel.cfg>1."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    model = vel.model

    def adapter(xx, tt, y, cls_token, **kw):  # the official sampler passes y= by keyword
        vel.batch_passes += 1
        vel.net_evals += 1 if xx.shape[0] == x.shape[0] else 2
        vel.calls += 1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            vz, vc, _ = model(xx.float(), tt.float(), y, cls_token=cls_token.float(), return_proj=False)
        return vz.float(), None, vc.float()

    kw = dict(num_steps=250, cfg_scale=vel.cfg, path_type="linear", cls_latents=c.float())
    if vel.cfg != 1.0:
        from types import SimpleNamespace  # the official sampler reads the class-token scale from args
        kw.update(guidance_low=vel.g_low, guidance_high=vel.g_high, args=SimpleNamespace(cls_cfg_scale=vel.cfg))
    out = reg_sampler.euler_maruyama_sampler(adapter, x.float(), y, **kw)
    if isinstance(out, (tuple, list)):
        return out[0].double(), (out[1].double() if len(out) > 1 and torch.is_tensor(out[1]) else None)
    return out.double(), None


@torch.no_grad()
def sde250_async(vel, reg_sampler, x: torch.Tensor, c: torch.Tensor, y: torch.Tensor, seed: int, alpha: float, steps: int = 250):
    """REG's Euler-Maruyama sampler with the semantic token on its own clock s = t/(t+alpha(1-t)).
    In its own time the token follows dc = [v_c - w(s)/2 * score(c,s)] ds + sqrt(w(s)) dW with w(s) = 2s, exactly as the image does
    in t. Stepping it with ds = s(t_next) - s(t) is the time-changed SDE (in t: drift times s'(t), squared diffusion w(s(t)) s'(t)),
    which keeps the marginals p_s. Both coefficients therefore change with alpha. alpha = 1 is the official sampler."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    phi = lambda t: t / (t + alpha * (1.0 - t))
    ts = torch.cat([torch.linspace(1.0, 0.04, steps, dtype=torch.float64), torch.zeros(1, dtype=torch.float64)])
    x, c = x.float().double(), c.float().double()
    score, w = reg_sampler.get_score_from_velocity, reg_sampler.compute_diffusion
    one = torch.ones(len(x), dtype=torch.float64, device=x.device)
    for i in range(steps):
        t, tn = ts[i], ts[i + 1]
        s, sn = phi(t), phi(tn)
        last = i == steps - 1
        if not last:
            ex, ec = torch.randn_like(x), torch.randn_like(c)
        vx, vc = vel(x, float(t), y, c)
        dx = vx - 0.5 * w(t) * score(vx, x, one * t)
        dc = vc - 0.5 * w(s) * score(vc, c, one * s)
        x = x + dx * (tn - t)
        c = c + dc * (sn - s)
        if not last:
            x = x + torch.sqrt(w(t)) * (ex * torch.sqrt(torch.abs(tn - t)))
            c = c + torch.sqrt(w(s)) * (ec * torch.sqrt(torch.abs(sn - s)))
    return x, c


# ----------------------------------------------------------------------------- statistics
def sem_stats(c: torch.Tensor) -> dict[str, float]:
    c = c.double()
    cc = c - c.mean(0, keepdim=True)
    ev = torch.linalg.eigvalsh(cc.T @ cc / max(len(c) - 1, 1)).clamp_min(0).flip(0)
    p = ev / ev.sum().clamp_min(1e-12)
    return {
        "rms": float(c.pow(2).mean().sqrt()),
        "centered_var": float(cc.pow(2).sum(1).mean()),
        "mean_energy_frac": float(c.mean(0).pow(2).sum() / c.pow(2).sum(1).mean().clamp_min(1e-12)),
        "pr_rank": float(ev.sum() ** 2 / ev.pow(2).sum().clamp_min(1e-12)),
        "entropy_rank": float(torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum())),
    }


def class_var_split(c: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
    c, y = c.double(), y.long()
    mu = c.mean(0)
    cls = y.unique()
    means = torch.stack([c[y == k].mean(0) for k in cls])
    within = sum(((c[y == k] - means[i]).pow(2).sum(1)).sum() for i, k in enumerate(cls)) / len(c)
    between = sum(((means[i] - mu).pow(2).sum() * (y == k).sum()) for i, k in enumerate(cls)) / len(c)
    tot = (c - mu).pow(2).sum(1).mean()
    return {"within_class_var": float(within), "between_class_var": float(between), "within_frac": float(within / tot.clamp_min(1e-12))}


def frechet(a: torch.Tensor, b: torch.Tensor, whiten_ref: torch.Tensor | None = None) -> float:
    """Frechet distance between Gaussians fitted to a and b (optionally in the whitened space of whiten_ref)."""
    a, b = a.double(), b.double()
    if whiten_ref is not None:
        r = whiten_ref.double()
        mu, cov = r.mean(0), torch.cov(r.T) + 1e-6 * torch.eye(r.shape[1], dtype=torch.float64)
        ev, U = torch.linalg.eigh(cov)
        W = U @ torch.diag(ev.clamp_min(1e-8).rsqrt()) @ U.T
        a, b = (a - mu) @ W, (b - mu) @ W
    m1, m2 = a.mean(0), b.mean(0)
    s1, s2 = torch.cov(a.T), torch.cov(b.T)
    ev1, U1 = torch.linalg.eigh(s1)
    s1h = U1 @ torch.diag(ev1.clamp_min(0).sqrt()) @ U1.T
    mid = torch.linalg.eigvalsh(s1h @ s2 @ s1h).clamp_min(0).sqrt().sum()
    return float((m1 - m2).pow(2).sum() + torch.trace(s1) + torch.trace(s2) - 2 * mid)


# ----------------------------------------------------------------------------- ADM
ADM_RE = {k: re.compile(rf"{p}:\s*([-+0-9.eE]+)") for k, p in
          (("is", "Inception Score"), ("fid", "FID"), ("sfid", "sFID"), ("precision", "Precision"), ("recall", "Recall"))}


def run_adm(adm_python: str, gd_dir: str, adm_dir: str, samples_npz: Path, cache_dir: Path) -> dict[str, float]:
    ev_py = str(Path(gd_dir) / "evaluations" / "evaluator.py")
    ref = str(Path(adm_dir) / "VIRTUAL_imagenet256_labeled.npz")
    env = os.environ.copy()
    if env.get("ADM_LD_LIBRARY_PATH"):
        env["LD_LIBRARY_PATH"] = env["ADM_LD_LIBRARY_PATH"]
    p = subprocess.run([adm_python, str(HERE / "adm_cached.py"), ev_py, ref, str(samples_npz), str(cache_dir)],
                       cwd=str(adm_dir), capture_output=True, text=True, env=env)
    out = p.stdout + "\n" + p.stderr
    (samples_npz.parent / "adm.log").write_text(out)
    if p.returncode != 0:
        raise RuntimeError(f"ADM failed rc={p.returncode}: {out[-2000:]}")
    res = {}
    for k, rx in ADM_RE.items():
        m = [x for x in rx.findall(out)]
        if k == "fid":  # avoid matching 'sFID'
            m = re.findall(r"(?<!s)FID:\s*([-+0-9.eE]+)", out)
        res[k] = float(m[-1]) if m else float("nan")
    return res


def save_grid(arr_u8: np.ndarray, path: Path, cols: int = 8) -> None:
    from PIL import Image
    g = np.asarray(arr_u8[: (len(arr_u8) // cols) * cols][:64])
    rows = len(g) // cols
    if rows == 0:
        return
    Image.fromarray(g.reshape(rows, cols, 256, 256, 3).transpose(0, 2, 1, 3, 4).reshape(rows * 256, cols * 256, 3)) \
        .resize((cols * 128, rows * 128)).save(path)


def write_json(p: Path, obj: Any) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=float))
    os.replace(tmp, p)
