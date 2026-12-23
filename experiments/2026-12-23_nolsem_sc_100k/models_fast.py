#!/usr/bin/env python3
"""Zero-waste computation-path models for the 2026-12-23 No-L_sem + SC 100K campaign.

Key design guarantees:
  1. 100% bidirectional state_dict compatibility with P17v2 (train_p17_2stage.py) and
     P2.2/P3.3 (train_reg_vreg.py) — strict=True load both ways.
  2. Physical computation-path bypass (NEVER computing unused branches behind lambda=0 / beta=0):
       - FastREGSiT.forward(..., return_proj=False): skips projectors[0].
       - FastREGSiT.forward(..., compute_v_cls=False): slices h[:, 1:] BEFORE norm_final &
         modulate and completely skips final_linear_cls (Stage 1 of Run 1, Run 1-XL, Run 3).
       - FastREGSiT.forward_repa_only(...): runs ONLY blocks[0..encoder_depth-1] + projectors[0],
         skipping blocks[encoder_depth:], final_layer, unpatchify, final_linear_cls (Run 3 1-bwd).
       - FastREGSiT.forward_cls_only(...): runs trunk under torch.no_grad(), skips projectors[0],
         final_layer.linear, unpatchify, and norm/modulate on all 256 image tokens; executes ONLY
         final_linear_cls(h_cls_mod) with grad (Stage 2A head-only).
       - FastAdaptiveDINOTail.forward(...): skips log_sigma_head completely (kept frozen in
         state_dict only for strict=True checkpoint parity).
  3. Static-graph compile wrappers avoid torch.compile graph breaks across fast paths.
"""
from __future__ import annotations

import copy
import importlib.util
import math
import re
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

SD_VAE_SCALE = 0.18215
SD_VAE_DEC_REPO = "stabilityai/sd-vae-ft-ema"
SD_VAE_DEC_REV = "f04b2c4b98319346dad8c65879f680b1997b204a"
DINOV2_MODEL_ID = "timm/vit_base_patch14_dinov2.lvd142m"
NULL_LABEL = 1000
NOISE_SEED = 1_234_567
CLS_NOISE_SEED = 2_234_567
SIGMAS = (0.1, 0.3, 0.5, 0.7, 0.9)

SIT_CONFIGS: dict[str, dict[str, int]] = {
    "B": dict(hidden_size=768, depth=12, num_heads=12, encoder_depth=4),
    "L": dict(hidden_size=1024, depth=24, num_heads=16, encoder_depth=8),
    "XL": dict(hidden_size=1152, depth=28, num_heads=16, encoder_depth=8),
}


def strip_sd_keys(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        kk = k
        while True:
            if kk.startswith("module."):
                kk = kk[len("module."):]
            elif kk.startswith("_orig_mod."):
                kk = kk[len("_orig_mod."):]
            else:
                break
        kk = kk.replace("._orig_mod.", ".")
        out[kk] = v
    return out


def infer_sit_size(sd: dict[str, torch.Tensor]) -> str:
    w = next(v for k, v in sd.items() if k.endswith("x_embedder.proj.weight"))
    depth = len({m.group(1) for k in sd for m in [re.match(r"(?:sit\.)?blocks\.(\d+)\.", k)] if m})
    for name, c in SIT_CONFIGS.items():
        if c["hidden_size"] == int(w.shape[0]) and c["depth"] == depth:
            return name
    raise ValueError(f"Unknown SiT size: hidden={int(w.shape[0])}, depth={depth}")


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


def matrix_entropy_erank(x: torch.Tensor) -> float:
    xf = x.detach().float()
    xc = xf - xf.mean(dim=0, keepdim=True)
    cov = (xc.T @ xc).double() / float(max(xc.shape[0], 1))
    ev = torch.linalg.eigvalsh(0.5 * (cov + cov.T)).clamp_min(0.0)
    s = ev.sum().clamp_min(1e-30)
    p = ev / s
    p_nz = p[p > 1e-12]
    return float(torch.exp(-(p_nz * p_nz.log()).sum()).item()) if len(p_nz) > 0 else 0.0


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


class FastREGSiT(nn.Module):
    """Exact Martinser/REG cls-token entanglement over REPA/models/sit.py with zero-waste paths."""

    def __init__(self, base_sit: nn.Module, modulate_fn, cls_token_dim: int = 768):
        super().__init__()
        self.sit = base_sit
        self._modulate = modulate_fn
        hidden_size = int(base_sit.x_embedder.proj.out_channels)
        self.cls_token_dim = int(cls_token_dim)

        self.cls_projectors2 = nn.Linear(cls_token_dim, hidden_size, bias=True)
        nn.init.xavier_uniform_(self.cls_projectors2.weight)
        nn.init.constant_(self.cls_projectors2.bias, 0.0)
        self.wg_norm = nn.LayerNorm(hidden_size, elementwise_affine=True, eps=1e-6)

        self.final_linear_cls = nn.Linear(hidden_size, cls_token_dim, bias=True)
        nn.init.constant_(self.final_linear_cls.weight, 0.0)
        nn.init.constant_(self.final_linear_cls.bias, 0.0)

    def embed_cond(self, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Compute t_emb + y_emb ONCE (enables shared CFG label-dropout mask in Run 3)."""
        t_emb = self.sit.t_embedder(t)
        y_emb = self.sit.y_embedder(y, self.training or self.sit.y_embedder.training)
        return t_emb + y_emb

    def embed_x(self, x: torch.Tensor) -> torch.Tensor:
        """Compute image patch embeddings + pos_embed ONCE (shared across Run 3 main & REPA passes)."""
        return self.sit.x_embedder(x) + self.sit.pos_embed

    def _embed_tokens(
        self, x: torch.Tensor, cls_token: torch.Tensor, x_tok: torch.Tensor | None = None
    ) -> torch.Tensor:
        if x_tok is None:
            x_tok = self.embed_x(x)
        cls_emb = self.wg_norm(self.cls_projectors2(cls_token)).unsqueeze(1)
        return torch.cat([cls_emb, x_tok], dim=1)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor,
        cls_token: torch.Tensor,
        return_proj: bool = True,
        compute_v_cls: bool = True,
        cond: torch.Tensor | None = None,
        x_tok: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        h = self._embed_tokens(x, cls_token, x_tok=x_tok)
        if cond is None:
            cond = self.embed_cond(t, y)

        h_proj = None
        enc_d = int(self.sit.encoder_depth)
        for i, blk in enumerate(self.sit.blocks):
            h = blk(h, cond)
            if return_proj and (i + 1) == enc_d:
                hp = h[:, 1:]
                B, T_p, D = hp.shape
                h_proj = self.sit.projectors[0](hp.reshape(-1, D)).reshape(B, T_p, -1)

        shift, scale = self.sit.final_layer.adaLN_modulation(cond).chunk(2, dim=-1)
        if compute_v_cls:
            h_mod = self._modulate(self.sit.final_layer.norm_final(h), shift, scale)
            v_cls = self.final_linear_cls(h_mod[:, 0])
            v_img = self.sit.unpatchify(self.sit.final_layer.linear(h_mod[:, 1:]))
            return v_img, v_cls, h_proj

        # Physical bypass: slice out cls token BEFORE norm_final & modulate, skip final_linear_cls completely!
        h_img_mod = self._modulate(self.sit.final_layer.norm_final(h[:, 1:]), shift, scale)
        v_img = self.sit.unpatchify(self.sit.final_layer.linear(h_img_mod))
        return v_img, None, h_proj

    def forward_repa_only(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor,
        cls_token: torch.Tensor,
        cond: torch.Tensor | None = None,
        x_tok: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run ONLY blocks[0..encoder_depth-1] + projectors[0] (skips tail blocks, final_layer, unpatchify, head_c)."""
        h = self._embed_tokens(x, cls_token, x_tok=x_tok)
        if cond is None:
            cond = self.embed_cond(t, y)
        enc_d = int(self.sit.encoder_depth)
        for i in range(enc_d):
            h = self.sit.blocks[i](h, cond)
        hp = h[:, 1:]
        B, T_p, D = hp.shape
        return self.sit.projectors[0](hp.reshape(-1, D)).reshape(B, T_p, -1)

    def forward_cls_only(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor,
        cls_token: torch.Tensor,
        cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Stage 2A head-only fast path: trunk under no_grad, skip projectors[0], final_layer.linear & unpatchify."""
        with torch.no_grad():
            h = self._embed_tokens(x, cls_token)
            if cond is None:
                cond = self.embed_cond(t, y)
            for blk in self.sit.blocks:
                h = blk(h, cond)
            shift, scale = self.sit.final_layer.adaLN_modulation(cond).chunk(2, dim=-1)
            h_cls_mod = self._modulate(self.sit.final_layer.norm_final(h[:, 0:1]), shift, scale).squeeze(1)
        return self.final_linear_cls(h_cls_mod)


# Static-graph wrappers so torch.compile & DDP generate one optimal bucketed graph per fast path.
class MainNoClsWrapper(nn.Module):
    def __init__(self, m: FastREGSiT):
        super().__init__()
        self.m = m

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor, c: torch.Tensor):
        v_img, _, h_proj = self.m(x, t, y, c, return_proj=True, compute_v_cls=False)
        return v_img, h_proj


class MainFullWrapper(nn.Module):
    def __init__(self, m: FastREGSiT):
        super().__init__()
        self.m = m

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor, c: torch.Tensor):
        return self.m(x, t, y, c, return_proj=True, compute_v_cls=True)


class MainNoProjNoClsWrapper(nn.Module):
    def __init__(self, m: FastREGSiT):
        super().__init__()
        self.m = m

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor, c: torch.Tensor,
        cond: torch.Tensor, x_tok: torch.Tensor | None = None,
    ):
        v_img, _, _ = self.m(x, t, y, c, return_proj=False, compute_v_cls=False, cond=cond, x_tok=x_tok)
        return v_img


class RepaOnlyWrapper(nn.Module):
    def __init__(self, m: FastREGSiT):
        super().__init__()
        self.m = m

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor, c: torch.Tensor,
        cond: torch.Tensor, x_tok: torch.Tensor | None = None,
    ):
        return self.m.forward_repa_only(x, t, y, c, cond=cond, x_tok=x_tok)


class Run3CombinedWrapper(nn.Module):
    """Single-module DDP-safe wrapper for Run 3 post-warmup (1 fwd/bwd, shared x_tok & cond, 0.0 REPA->DINO)."""

    def __init__(self, m: FastREGSiT):
        super().__init__()
        self.m = m

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor, c_t: torch.Tensor):
        x_tok = self.m.embed_x(x)
        cond = self.m.embed_cond(t, y)
        v_img, _, _ = self.m(x, t, y, c_t, return_proj=False, compute_v_cls=False, cond=cond, x_tok=x_tok)
        h_proj = self.m.forward_repa_only(x, t, y, c_t.detach(), cond=cond, x_tok=x_tok)
        return v_img, h_proj


class ClsTrunkWrapper(nn.Module):
    """Stage 2A frozen-trunk wrapper returning h_cls_mod (preserves y_embedder.training dropout, compilable)."""

    def __init__(self, m: FastREGSiT):
        super().__init__()
        self.m = m

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor, c_t: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            h = self.m._embed_tokens(x, c_t)
            cond = self.m.embed_cond(t, y)
            for blk in self.m.sit.blocks:
                h = blk(h, cond)
            shift, scale = self.m.sit.final_layer.adaLN_modulation(cond).chunk(2, dim=-1)
            return self.m._modulate(self.m.sit.final_layer.norm_final(h[:, 0:1]), shift, scale).squeeze(1)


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

    def __init__(self, blocks: list[nn.Module], norm: nn.Module, embed_dim: int = 768, sigma_0: float = 0.1):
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


def load_repa_sit_module(repa_dir: str | Path):
    p = Path(repa_dir) / "models" / "sit.py"
    sys.path.insert(0, str(Path(repa_dir)))
    spec = importlib.util.spec_from_file_location("repa_sit", str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["repa_sit"] = mod
    spec.loader.exec_module(mod)
    return mod


def build_fast_reg_sit(repa_dir: str | Path, size: str = "B", seed: int = 0, cls_token_dim: int = 768) -> FastREGSiT:
    c = SIT_CONFIGS[size]
    repa_sit = load_repa_sit_module(repa_dir)
    torch.manual_seed(seed)
    base = repa_sit.SiT(
        path_type="linear",
        input_size=32,
        patch_size=2,
        in_channels=4,
        hidden_size=c["hidden_size"],
        decoder_hidden_size=c["hidden_size"],
        encoder_depth=c["encoder_depth"],
        depth=c["depth"],
        num_heads=c["num_heads"],
        mlp_ratio=4.0,
        class_dropout_prob=0.1,
        num_classes=1000,
        use_cfg=True,
        z_dims=[cls_token_dim],
        projector_dim=2048,
        fused_attn=True,
        qk_norm=False,
    )
    return FastREGSiT(base, repa_sit.modulate, cls_token_dim=cls_token_dim)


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


def preprocess_u8_to_dino224(imgs_u8: torch.Tensor, mean_t: torch.Tensor, std_t: torch.Tensor) -> torch.Tensor:
    x = imgs_u8.float() / 255.0
    if x.shape[-1] != 224 or x.shape[-2] != 224:
        x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False)
    return (x - mean_t) / std_t


def build_dino_stack(dev: torch.device, num_unfrozen: int = 4):
    full, dm, ds = load_timm_dinov2_b14(dev)
    split = 12 - int(num_unfrozen)
    repa_tail = DINOFrozenTail(
        [copy.deepcopy(full.blocks[i]) for i in range(split, 12)], copy.deepcopy(full.norm)
    ).to(dev).eval().requires_grad_(False)
    vreg_tail = FastAdaptiveDINOTail(
        [copy.deepcopy(full.blocks[i]) for i in range(split, 12)], copy.deepcopy(full.norm), embed_dim=768, sigma_0=0.1
    ).to(dev).eval()
    dino_early = DINOEarlyTrunk(full, split_idx=split).to(dev).eval().requires_grad_(False)
    return dino_early, repa_tail, vreg_tail, dm, ds
