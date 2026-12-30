#!/usr/bin/env python3
"""SiT with 2x2 compressed semantic tokens (U4C) and the split DINOv2-B/14 tail. Based on models_fast.py of 2026-12-30_u1pf_v2_400k."""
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


K_TOK, D_TOK = 4, 192   # U4C: 2x2 spatial tokens in the order TL, TR, BL, BR. Between the modules z travels as one flat vector (B, 4 * 192 = 768), so noise, samplers and scoring are those of U1-PF.
quads = lambda z: z.reshape(z.shape[0], K_TOK, -1)


def pool_2x2(h: torch.Tensor) -> torch.Tensor:
    """(B, 256, D) patch tokens -> (B, 4, D): the mean of each 8x8 quarter of the 16x16 grid."""
    B, N, D = h.shape
    assert N == 256
    return h.float().reshape(B, 2, 8, 2, 8, D).mean(dim=(2, 4)).reshape(B, K_TOK, D)


def up_16x16(h: torch.Tensor) -> torch.Tensor:
    """(B, 4, D) -> (B, 256, D): every token fills its own 8x8 quarter."""
    B, _, D = h.shape
    return h.reshape(B, 2, 2, D).repeat_interleave(8, dim=1).repeat_interleave(8, dim=2).reshape(B, 256, D)


def sincos_2x2(d: int) -> torch.Tensor:
    """Fixed 2D sin-cos embedding of the 2x2 grid, the same formula as the SiT image tokens (REPA get_2d_sincos_pos_embed)."""
    w = 1.0 / 10000 ** (torch.arange(d // 4, dtype=torch.float64) / (d / 4)); f = lambda p: torch.cat([torch.sin(p[:, None] * w), torch.cos(p[:, None] * w)], 1)
    row, col = torch.tensor([0., 0., 1., 1.], dtype=torch.float64), torch.tensor([0., 1., 0., 1.], dtype=torch.float64)
    return torch.cat([f(col), f(row)], 1).float()[None]


class Proj2x2(nn.Module):
    """Frozen PCA 768 -> 192 with ONE global scale (no whitening): z = ((u - mean) @ proj) / scale. Four buffers, no parameters."""
    KEYS = ("pca_mean", "pca_proj", "pca_scale", "pca_var_explained")

    def __init__(self, sd: dict | None = None):
        super().__init__()
        for k, shape in zip(self.KEYS, ((768,), (768, D_TOK), (), ())): self.register_buffer(k, torch.zeros(shape))
        if sd is not None: self.load_state_dict({k: sd[k] for k in self.KEYS}, strict=True)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """(B, 4, 768) -> (B, 4, 192) in float32. The product runs in float64: under TF32 it would keep only 10 bits and depend on the caller."""
        with torch.autocast(u.device.type, enabled=False): return (((u.float() - self.pca_mean).double() @ self.pca_proj.double()) / self.pca_scale).float()

    @classmethod
    @torch.no_grad()
    def fit(cls, h_cls_f: torch.Tensor, h_2x2_f: torch.Tensor) -> "Proj2x2":
        x = h_2x2_f.reshape(-1, 768).double(); mean = x.mean(0); xc = x - mean
        ev, vec = torch.linalg.eigh(xc.T @ xc / len(xc)); proj = vec[:, -D_TOK:].flip(1); rms = lambda a: a.pow(2).mean(-1).sqrt().mean()
        proj = proj * torch.where(proj.gather(0, proj.abs().argmax(0, keepdim=True)) < 0, -1.0, 1.0)   # fixed signs
        return cls({"pca_mean": mean.float(), "pca_proj": proj.float(), "pca_scale": (rms((h_2x2_f.double() - mean) @ proj) / rms(h_cls_f.double())).float(), "pca_var_explained": (ev[-D_TOK:].sum() / ev.sum()).float()})


def make_z(pca: Proj2x2, u_2x2: torch.Tensor, h_2x2_f: torch.Tensor):
    """Compressed tokens on the RMS of their own frozen reference token. Returns flat z (B, 768), the flat reference, and mean RMS before / of the reference."""
    r = pca(h_2x2_f); z, raw, ref = apply_reference_rms_constraint(pca(u_2x2), r, eps=1e-6)   # RMS over dim=-1: per image and per token
    return z.flatten(1), r.flatten(1), raw.mean(1), ref.mean(1)


def apply_reference_rms_constraint(
    u_phi: torch.Tensor, r_frozen: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact per-sample Sphere Constraint: RMS(mu) == RMS(r_frozen.detach())."""
    rms_raw = u_phi.pow(2).mean(dim=-1, keepdim=True).clamp_min(0.0).sqrt()
    rms_ref = r_frozen.detach().pow(2).mean(dim=-1, keepdim=True).clamp_min(0.0).sqrt()
    mu = u_phi * (rms_ref / (rms_raw + eps))
    return mu, rms_raw.squeeze(-1), rms_ref.squeeze(-1)


class FastREGSiT(nn.Module):
    """REPA SiT that sees z (B, 4, 192) twice: 4 prepended tokens, and a zero-init spatial broadcast onto the 256 image tokens at block 0."""

    def __init__(self, base_sit: nn.Module, modulate_fn, cls_token_dim: int = D_TOK):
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
        nn.init.constant_(self.final_linear_cls.bias, 0.0)   # never used (no v_cls, no L_sem): kept frozen at 0 as in U1-PF

        self.register_buffer("sem_pos_embed", sincos_2x2(hidden_size))
        self.spatial_proj = nn.Linear(cls_token_dim, hidden_size, bias=True)
        nn.init.zeros_(self.spatial_proj.weight); nn.init.zeros_(self.spatial_proj.bias)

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
        z = quads(cls_token)
        sem_tok = self.wg_norm(self.cls_projectors2(z)) + self.sem_pos_embed
        return torch.cat([sem_tok, x_tok + up_16x16(self.spatial_proj(z))], dim=1)   # linear per token, so projecting before the 8x8 repeat gives the same values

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
                hp = h[:, K_TOK:]
                B, T_p, D = hp.shape
                h_proj = self.sit.projectors[0](hp.reshape(-1, D)).reshape(B, T_p, -1)

        shift, scale = self.sit.final_layer.adaLN_modulation(cond).chunk(2, dim=-1)
        if compute_v_cls:
            raise NotImplementedError("U4C-PF has no semantic velocity head")

        # Physical bypass: slice out cls token BEFORE norm_final & modulate, skip final_linear_cls completely!
        h_img_mod = self._modulate(self.sit.final_layer.norm_final(h[:, K_TOK:]), shift, scale)
        v_img = self.sit.unpatchify(self.sit.final_layer.linear(h_img_mod))
        return v_img, None, h_proj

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
        h_2x2 = pool_2x2(h[:, 1:])
        delta_mu = self.mu_delta(h_2x2)
        return h_2x2 + delta_mu, delta_mu   # (B, 4, 768)


def load_repa_sit_module(repa_dir: str | Path):
    p = Path(repa_dir) / "models" / "sit.py"
    sys.path.insert(0, str(Path(repa_dir)))
    spec = importlib.util.spec_from_file_location("repa_sit", str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["repa_sit"] = mod
    spec.loader.exec_module(mod)
    return mod


def build_fast_reg_sit(repa_dir: str | Path, size: str = "B", seed: int = 0, cls_token_dim: int = D_TOK) -> FastREGSiT:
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
        z_dims=[768],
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
