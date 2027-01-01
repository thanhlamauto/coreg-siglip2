"""DINOv2-B/14 stack (frozen trunk, frozen tail, trainable tail) and CLS statistics.

Ported from revo_mmdit_coco_150k/code/dino.py with lazy timm import so CPU unit tests
can import the helpers without timm installed.
"""
from __future__ import annotations

import copy
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

DINOV2_MODEL_ID = "timm/vit_base_patch14_dinov2.lvd142m"


def strip_sd_keys(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        kk = k
        while True:
            if kk.startswith("module."):
                kk = kk[len("module.") :]
            elif kk.startswith("_orig_mod."):
                kk = kk[len("_orig_mod.") :]
            else:
                break
        kk = kk.replace("._orig_mod.", ".")
        out[kk] = v
    return out


def param_checksum(params: Any) -> float:
    return sum(float(p.detach().double().abs().sum().item()) for p in params)


def matrix_effective_rank(x: torch.Tensor) -> float:
    xf = x.detach().float()
    xc = xf - xf.mean(dim=0, keepdim=True)
    cov = (xc.T @ xc).double() / float(max(xc.shape[0], 1))
    ev = torch.linalg.eigvalsh(0.5 * (cov + cov.T)).clamp_min(0.0)
    s1 = float(ev.sum().item())
    s2 = float(ev.pow(2).sum().item())
    return (s1 * s1 / max(s2, 1e-30)) if s1 > 1e-12 else 0.0


def mean_energy_frac(x: torch.Tensor) -> float:
    xd = x.detach().double()
    num = float(xd.mean(dim=0).pow(2).sum().item())
    den = float(xd.pow(2).sum(dim=-1).mean().item())
    return num / max(den, 1e-15)


def apply_reference_rms_constraint(
    u_phi: torch.Tensor, r_frozen: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact per-sample Sphere Constraint: RMS(mu) == RMS(r_frozen.detach())."""
    rms_raw = u_phi.pow(2).mean(dim=-1, keepdim=True).clamp_min(0.0).sqrt()
    rms_ref = r_frozen.detach().pow(2).mean(dim=-1, keepdim=True).clamp_min(0.0).sqrt()
    mu = u_phi * (rms_ref / (rms_raw + eps))
    return mu, rms_raw.squeeze(-1), rms_ref.squeeze(-1)


class DINOEarlyTrunk(nn.Module):
    def __init__(self, dino: nn.Module, split_idx: int):
        super().__init__()
        dino.blocks = nn.Sequential(*list(dino.blocks[:split_idx]))
        dino.norm = nn.Identity()
        self.dino = dino

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dino.forward_features(x)


class DINOFrozenTail(nn.Module):
    def __init__(self, blocks: list[nn.Module], norm: nn.Module):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)
        self.norm = norm

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)
        return h[:, 0], h[:, 1:]


class FastAdaptiveDINOTail(nn.Module):
    """Adaptive DINOv2 tail without variational overhead.

    State dict keys match P17v2/P2.2 VariationalDINOTail 1-for-1 (log_sigma_head is kept
    strictly frozen and NEVER invoked in forward()).
    """

    def __init__(
        self,
        blocks: list[nn.Module],
        norm: nn.Module,
        embed_dim: int = 768,
        sigma_0: float = 0.1,
    ):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)
        self.norm = norm
        self.mu_delta = nn.Linear(embed_dim, embed_dim, bias=True)
        nn.init.zeros_(self.mu_delta.weight)
        nn.init.zeros_(self.mu_delta.bias)
        self.log_sigma_head = nn.Linear(embed_dim, embed_dim, bias=True)
        nn.init.zeros_(self.log_sigma_head.weight)
        nn.init.constant_(self.log_sigma_head.bias, math.log(sigma_0))
        for p in self.log_sigma_head.parameters():
            p.requires_grad = False

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)
        h_cls = h[:, 0]
        delta_mu = self.mu_delta(h_cls)
        mu = h_cls + delta_mu
        return mu, delta_mu


def load_timm_dinov2_b14(dev: torch.device) -> tuple[nn.Module, torch.Tensor, torch.Tensor]:
    import timm

    m = None
    for cid in (f"hf-hub:{DINOV2_MODEL_ID}", "vit_base_patch14_dinov2.lvd142m"):
        for kw in (
            dict(pretrained=True, num_classes=0, img_size=224, dynamic_img_size=True),
            dict(pretrained=True, num_classes=0),
        ):
            try:
                m = timm.create_model(cid, **kw)
                break
            except Exception:
                pass
        if m is not None:
            break
    assert m is not None, f"Failed to load {DINOV2_MODEL_ID}"
    assert int(getattr(m, "num_prefix_tokens", -1)) == 1
    assert len(m.blocks) == 12
    cfg = timm.data.resolve_model_data_config(m)
    mean_t = torch.tensor(cfg["mean"], device=dev, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(cfg["std"], device=dev, dtype=torch.float32).view(1, 3, 1, 1)
    m = m.eval().requires_grad_(False).to(dev)
    return m, mean_t, std_t


def preprocess_u8_to_dino224(
    imgs_u8: torch.Tensor, mean_t: torch.Tensor, std_t: torch.Tensor
) -> torch.Tensor:
    x = imgs_u8.float() / 255.0
    if x.shape[-1] != 224 or x.shape[-2] != 224:
        x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False)
    return (x - mean_t) / std_t


def build_dino_stack(dev: torch.device, num_unfrozen: int = 4):
    full, dm, ds = load_timm_dinov2_b14(dev)
    split = 12 - int(num_unfrozen)
    repa_tail = (
        DINOFrozenTail(
            [copy.deepcopy(full.blocks[i]) for i in range(split, 12)],
            copy.deepcopy(full.norm),
        )
        .to(dev)
        .eval()
        .requires_grad_(False)
    )
    vreg_tail = (
        FastAdaptiveDINOTail(
            [copy.deepcopy(full.blocks[i]) for i in range(split, 12)],
            copy.deepcopy(full.norm),
            embed_dim=768,
            sigma_0=0.1,
        )
        .to(dev)
        .eval()
    )
    dino_early = DINOEarlyTrunk(full, split_idx=split).to(dev).eval().requires_grad_(False)
    return dino_early, repa_tail, vreg_tail, dm, ds
