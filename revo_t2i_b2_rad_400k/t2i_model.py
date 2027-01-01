"""REVO Pure Unified (U1-PF v2, K=1 CLS) on SiT-B/2 Text-to-Image (RAD App. A.4 protocol).

Time convention (SiT / REPA / RAD / REVO-MMDiT):
  t = 0 is clean latent, t = 1 is pure Gaussian noise.
  x_t = (1 - t) * x_0 + t * eps, target velocity v = eps - x_0.
  ODE integrates t = 1 -> 0 (dt < 0).

Text conditioning (RAD App. A.4 exact):
  - Qwen3-0.6B last hidden states (B, L=64, 1024) -> RMSNorm -> Linear(1024, d), prepended in-context
    with a boolean key mask (True = valid token).
  - Masked mean pooled caption embedding -> Linear(1024, d) -> SiLU -> Linear(d, d), added to t_emb
    for adaLN conditioning.
  - Caption dropout sets text_mask = False and text_h = 0 on dropped rows.

Pass 2 (UnifiedPrior):
  - Shares the exact 12 SiTBlock weights + FinalLayer adaLN/norm with Pass 1 via PriorGate (~1.8M).
  - Attention is strictly one-way: CLS -> [text, CLS].
  - text() computes K, V for the text stream ONCE at s = 0 and caches them for all K noise levels
    during training and all ODE steps during inference.
  - NaN-safe for all-False text_mask: text() uses safe_mask with col 0 = True for all-False rows,
    while cls_step() uses the TRUE text_mask (plus eye(K) self-attention so every row has >= 1 True).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _no_autocast(dev: torch.device):
    return torch.autocast(device_type=dev.type, enabled=False)


def _bf16_autocast(dev: torch.device, enabled: bool):
    return torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=enabled)


def bc(v: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return v.view(-1, *([1] * (x.ndim - 1)))


def mix(x: torch.Tensor, e: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    t = bc(t, x)
    return (1.0 - t) * x + t * e


def rms(c: torch.Tensor) -> torch.Tensor:
    return c.pow(2).mean(dim=-1, keepdim=True).sqrt()


def sig(v: float) -> float:
    return float(f"{v:.5g}")


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def get_1d_sincos_pos_embed_from_grid(embed_dim: int, pos: np.ndarray) -> np.ndarray:
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.0
    omega = 1.0 / (10000.0 ** omega)
    pos = pos.reshape(-1)
    out = np.einsum("m,d->md", pos, omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


def get_2d_sincos_pos_embed(embed_dim: int, grid_size: int) -> np.ndarray:
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)
    grid = np.stack(grid, axis=0).reshape([2, 1, grid_size, grid_size])
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])
    return np.concatenate([emb_h, emb_w], axis=1)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


class PatchEmbed2D(nn.Module):
    def __init__(self, img_size: int, patch_size: int, in_chans: int, embed_dim: int):
        super().__init__()
        assert img_size % patch_size == 0
        self.img_size = (img_size, img_size)
        self.patch_size = (patch_size, patch_size)
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.proj = nn.Conv2d(
            in_chans, embed_dim, kernel_size=patch_size, stride=patch_size, bias=True
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def positional_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device)
            / half
        )
        args = t[:, None].float() * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return emb

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        freq = self.positional_embedding(t, self.frequency_embedding_size).to(
            self.mlp[0].weight.dtype
        )
        return self.mlp(freq)


class Mlp(nn.Module):
    def __init__(self, in_features: int, hidden_features: int):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features, bias=True)
        self.act = nn.GELU(approximate="tanh")
        self.fc2 = nn.Linear(hidden_features, in_features, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


def build_projector(hidden_size: int, projector_dim: int, z_dim: int) -> nn.Module:
    return nn.Sequential(
        nn.Linear(hidden_size, projector_dim),
        nn.SiLU(),
        nn.Linear(projector_dim, projector_dim),
        nn.SiLU(),
        nn.Linear(projector_dim, z_dim),
    )


class TextConditioner(nn.Module):
    """RAD App. A.4 text conditioning for Qwen3-0.6B hidden states."""

    def __init__(self, text_dim: int = 1024, hidden_size: int = 768):
        super().__init__()
        self.norm = RMSNorm(text_dim, eps=1e-6)
        self.token_proj = nn.Linear(text_dim, hidden_size, bias=True)
        self.pool_mlp = nn.Sequential(
            nn.Linear(text_dim, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )

    def forward(
        self, text_h: torch.Tensor, text_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mask = text_mask.bool()
        mask_f = mask.unsqueeze(-1).to(text_h.dtype)
        # Zero padded/dropped positions strictly before norm/proj
        h_clean = text_h * mask_f
        tok = self.token_proj(self.norm(h_clean)) * mask_f
        with _no_autocast(text_h.device):
            m32 = mask.unsqueeze(-1).float()
            denom = m32.sum(dim=1).clamp_min(1.0)
            pooled = (h_clean.float() * m32).sum(dim=1) / denom
            pool_emb = self.pool_mlp(pooled)
        return tok, pool_emb


class MaskedAttention(nn.Module):
    """Multi-head attention with explicit qkv/out helpers for UnifiedPrior KV caching."""

    def __init__(self, dim: int, num_heads: int, qk_norm: bool = False):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.q_norm = RMSNorm(self.head_dim, eps=1e-6) if qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim, eps=1e-6) if qk_norm else nn.Identity()
        self.proj = nn.Linear(dim, dim, bias=True)

    def qkv_proj(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        return self.q_norm(q), self.k_norm(k), v

    def out_proj(self, attn_out: torch.Tensor) -> torch.Tensor:
        b, h, n, d = attn_out.shape
        return self.proj(attn_out.transpose(1, 2).reshape(b, n, h * d))

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        q, k, v = self.qkv_proj(x)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.out_proj(out)


class SiTBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float = 4.0, qk_norm: bool = False):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = MaskedAttention(hidden_size, num_heads=num_heads, qk_norm=qk_norm)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.mlp = Mlp(hidden_size, int(hidden_size * mlp_ratio))
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True),
        )

    def pre_attn(self, x: torch.Tensor, c: torch.Tensor):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=-1)
        )
        h = modulate(self.norm1(x), shift_msa, scale_msa)
        return self.attn.qkv_proj(h), (x, gate_msa, shift_mlp, scale_mlp, gate_mlp)

    def post_attn(self, attn_out: torch.Tensor, x: torch.Tensor, gate_msa, shift_mlp, scale_mlp, gate_mlp):
        x = x + gate_msa.unsqueeze(1) * self.attn.out_proj(attn_out)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x

    def forward(self, x: torch.Tensor, c: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        (q, k, v), rest = self.pre_attn(x, c)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.post_attn(out, *rest)


class FinalLayer(nn.Module):
    def __init__(self, hidden_size: int, patch_size: int, out_channels: int):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True),
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        return self.linear(modulate(self.norm_final(x), shift, scale))


class RevoSiTT2I(nn.Module):
    """SiT-B/2 text-to-image backbone with optional single REVO CLS prefix token."""

    def __init__(
        self,
        input_size: int = 32,
        patch_size: int = 2,
        in_channels: int = 4,
        hidden_size: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        encoder_depth: int = 4,
        cls_dim: int = 768,
        z_dim: int = 768,
        projector_dim: int = 2048,
        text_dim: int = 1024,
        max_text_len: int = 64,
        use_cls: bool = True,
        qk_norm: bool = False,
    ):
        super().__init__()
        assert 1 <= encoder_depth <= depth
        self.in_channels = in_channels
        self.out_channels = in_channels
        self.patch_size = patch_size
        self.hidden_size = hidden_size
        self.depth = depth
        self.num_heads = num_heads
        self.encoder_depth = encoder_depth
        self.cls_dim = cls_dim
        self.z_dim = z_dim
        self.text_dim = text_dim
        self.max_text_len = max_text_len
        self.use_cls = use_cls
        self.fast = True

        self.x_embedder = PatchEmbed2D(input_size, patch_size, in_channels, hidden_size)
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.text_cond = TextConditioner(text_dim=text_dim, hidden_size=hidden_size)
        self.num_patches = self.x_embedder.num_patches
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.num_patches, hidden_size), requires_grad=False
        )
        self.blocks = nn.ModuleList(
            [SiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio, qk_norm=qk_norm) for _ in range(depth)]
        )
        self.projector = build_projector(hidden_size, projector_dim, z_dim)
        self.final_layer = FinalLayer(hidden_size, patch_size, in_channels)

        if self.use_cls:
            self.cls_proj = nn.Linear(cls_dim, hidden_size, bias=True)
            self.wg_norm = nn.LayerNorm(hidden_size, eps=1e-6)
            self.sem_tok_pos = nn.Parameter(torch.zeros(1, 1, hidden_size))

        self.initialize_weights()

    def initialize_weights(self):
        def _basic_init(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        self.apply(_basic_init)
        pe = get_2d_sincos_pos_embed(self.hidden_size, int(self.num_patches ** 0.5))
        self.pos_embed.data.copy_(torch.from_numpy(pe).float().unsqueeze(0))

        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view(w.shape[0], -1))
        nn.init.zeros_(self.x_embedder.proj.bias)

        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        for blk in self.blocks:
            nn.init.zeros_(blk.adaLN_modulation[-1].weight)
            nn.init.zeros_(blk.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.final_layer.linear.weight)
        nn.init.zeros_(self.final_layer.linear.bias)

        if self.use_cls:
            nn.init.xavier_uniform_(self.cls_proj.weight)
            nn.init.zeros_(self.cls_proj.bias)
            nn.init.zeros_(self.sem_tok_pos)

    def unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        c = self.out_channels
        p = self.patch_size
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]
        x = x.reshape(x.shape[0], h, w, p, p, c)
        x = torch.einsum("nhwpqc->nchpwq", x)
        return x.reshape(x.shape[0], c, h * p, w * p)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        text_h: torch.Tensor,
        text_mask: torch.Tensor,
        c_in: torch.Tensor | None = None,
        return_zs: bool = False,
    ):
        b = x.shape[0]
        x_img = self.x_embedder(x) + self.pos_embed.to(x.dtype)
        txt_tok, txt_pool = self.text_cond(text_h, text_mask)
        with _no_autocast(x.device):
            c = self.t_embedder(t.float()) + txt_pool.float()
            if self.use_cls:
                assert c_in is not None, "c_in required when use_cls=True"
                sem = self.wg_norm(self.cls_proj(c_in.float()))[:, None] + self.sem_tok_pos
        c = c.to(x_img.dtype)
        txt_tok = txt_tok.to(x_img.dtype)

        if self.use_cls:
            seq = torch.cat([txt_tok, sem.to(x_img.dtype), x_img], dim=1)
            tail_ones = torch.ones((b, 1 + self.num_patches), dtype=torch.bool, device=x.device)
        else:
            seq = torch.cat([txt_tok, x_img], dim=1)
            tail_ones = torch.ones((b, self.num_patches), dtype=torch.bool, device=x.device)
        key_mask = torch.cat([text_mask.bool(), tail_ones], dim=1)
        attn_mask = key_mask[:, None, None, :]

        zs = None
        for i, blk in enumerate(self.blocks):
            seq = blk(seq, c, attn_mask=attn_mask)
            if return_zs and (i + 1) == self.encoder_depth:
                patches = seq[:, -self.num_patches :]
                zs = self.projector(patches.reshape(-1, self.hidden_size)).reshape(
                    b, self.num_patches, -1
                )

        patches_out = seq[:, -self.num_patches :]
        v = self.unpatchify(self.final_layer(patches_out, c))
        return (v, zs) if return_zs else v


class PriorGate(nn.Module):
    """Lightweight (~1.8M) mode adapter turning the shared SiT-B/2 blocks into a text-to-CLS prior."""

    def __init__(self, d: int = 768, cls_dim: int = 768):
        super().__init__()
        self.prior_in_proj = nn.Linear(cls_dim, d, bias=True)
        self.prior_in_norm = nn.LayerNorm(d, eps=1e-6)
        self.prior_skip = nn.Linear(cls_dim, cls_dim, bias=True)
        self.prior_out_head = nn.Linear(d, cls_dim, bias=True)
        self.prior_mode_tok = nn.Parameter(torch.zeros(1, 1, d))
        self.prior_mode_cond = nn.Parameter(torch.zeros(1, d))
        nn.init.eye_(self.prior_skip.weight)
        nn.init.zeros_(self.prior_skip.bias)
        nn.init.zeros_(self.prior_out_head.weight)
        nn.init.zeros_(self.prior_out_head.bias)

    @torch.no_grad()
    def init_from(self, net: RevoSiTT2I):
        self.prior_in_proj.load_state_dict(net.cls_proj.state_dict())
        self.prior_in_norm.load_state_dict(net.wg_norm.state_dict())


def _safe_text_mask(text_mask: torch.Tensor) -> torch.Tensor:
    """For text-only self-attention, turn col 0 True on all-False rows to prevent sdpa NaNs.

    The TRUE text_mask is always kept and passed to cls_step so dropped captions contribute 0.
    """
    m = text_mask.bool().clone()
    empty_rows = ~m.any(dim=1)
    if empty_rows.any():
        m[empty_rows, 0] = True
    return m


class UnifiedPrior(nn.Module):
    """One-way text-to-CLS flow prior sharing the 12 SiT blocks with KV caching.

    text(text_h, text_mask) runs once per caption at s = 0 and caches (k_t, v_t) per block.
    forward(c, s, ...) accepts c of shape (B * K, cls_dim) with K noise levels contiguous per caption.
    """

    def __init__(self, net: RevoSiTT2I, gate: PriorGate):
        super().__init__()
        self.net = net
        self.gate = gate
        self.cls_dim = net.cls_dim

    def _cond(self, s: torch.Tensor, txt_pool: torch.Tensor) -> torch.Tensor:
        with _no_autocast(s.device):
            return self.net.t_embedder(s.float()) + txt_pool.float() + self.gate.prior_mode_cond.float()

    def text(self, text_h: torch.Tensor, text_mask: torch.Tensor):
        mask = text_mask.bool()
        txt_tok, txt_pool = self.net.text_cond(text_h, mask)
        b = text_h.shape[0]
        c_txt = self._cond(torch.zeros(b, device=text_h.device), txt_pool).to(txt_tok.dtype)
        # Safe mask ONLY for text-to-text attention (prevents all-masked softmax NaN)
        attn_mask = _safe_text_mask(mask)[:, None, None, :]
        kv_list = []
        h = txt_tok
        for blk in self.net.blocks:
            (q, k, v), rest = blk.pre_attn(h, c_txt)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
            h = blk.post_attn(out, *rest)
            kv_list.append((k, v))
        return kv_list, txt_pool, mask

    def forward(
        self,
        c: torch.Tensor,
        s: torch.Tensor,
        text_h: torch.Tensor | None = None,
        text_mask: torch.Tensor | None = None,
        kv_cache=None,
    ) -> torch.Tensor:
        if kv_cache is None:
            assert text_h is not None and text_mask is not None
            kv_list, txt_pool, mask = self.text(text_h, text_mask)
        else:
            kv_list, txt_pool, mask = kv_cache

        b = mask.shape[0]
        l = mask.shape[1]
        k_rep = c.shape[0] // b
        assert k_rep * b == c.shape[0]
        dtype = kv_list[0][0].dtype

        pool_rep = txt_pool.repeat_interleave(k_rep, dim=0)
        cm = self._cond(s, pool_rep).to(dtype)  # (B*K, d)
        cm_bk = cm.reshape(b, k_rep, -1)

        with _no_autocast(c.device):
            h = self.gate.prior_in_norm(self.gate.prior_in_proj(c.float()))[:, None] + self.gate.prior_mode_tok
        h = h.to(dtype).reshape(b, k_rep, -1)

        # Build exact one-way mask (B, 1, K, L + K): left = TRUE text_mask, right = eye(K)
        left = mask[:, None, None, :].expand(b, 1, k_rep, l)
        right = torch.eye(k_rep, dtype=torch.bool, device=c.device)[None, None, :, :].expand(
            b, 1, k_rep, k_rep
        )
        cls_mask = torch.cat([left, right], dim=-1)

        for blk, (kt, vt) in zip(self.net.blocks, kv_list):
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                blk.adaLN_modulation(cm_bk).chunk(6, dim=-1)
            )
            hn = blk.norm1(h) * (1.0 + scale_msa) + shift_msa
            qc, kc, vc = blk.attn.qkv_proj(hn)  # (B, H, K, Dh)
            k_all = torch.cat([kt, kc], dim=2)
            v_all = torch.cat([vt, vc], dim=2)
            out = F.scaled_dot_product_attention(qc, k_all, v_all, attn_mask=cls_mask)
            h = h + gate_msa * blk.attn.out_proj(out)
            h2 = blk.norm2(h) * (1.0 + scale_mlp) + shift_mlp
            h = h + gate_mlp * blk.mlp(h2)

        h_flat = h.reshape(b * k_rep, -1)
        shift_f, scale_f = self.net.final_layer.adaLN_modulation(cm).chunk(2, dim=-1)
        hf = self.net.final_layer.norm_final(h_flat) * (1.0 + scale_f) + shift_f
        with _no_autocast(c.device):
            return self.gate.prior_out_head(hf.float()) + self.gate.prior_skip(c.float())


def drop_captions(
    text_h: torch.Tensor,
    text_mask: torch.Tensor,
    p: float,
    gen: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if p <= 0.0:
        return text_h, text_mask
    drop = torch.rand(text_h.shape[0], device=text_h.device, generator=gen) < p
    if not drop.any():
        return text_h, text_mask
    h_out = torch.where(drop[:, None, None], torch.zeros_like(text_h), text_h)
    m_out = text_mask.bool() & (~drop[:, None])
    return h_out, m_out


def prior_loss(
    prior: UnifiedPrior,
    c0: torch.Tensor,
    text_h: torch.Tensor,
    text_mask: torch.Tensor,
    k: int,
    amp: bool,
    drop: float = 0.0,
    gen: torch.Generator | None = None,
) -> torch.Tensor:
    assert not c0.requires_grad, "c0 passed to prior_loss must be detached"
    th, tm = drop_captions(text_h, text_mask, drop, gen=gen)
    c0_rep = c0.float().repeat_interleave(k, dim=0)
    s = torch.rand(c0_rep.shape[0], device=c0.device, generator=gen)
    e = torch.randn(c0_rep.shape, device=c0.device, generator=gen)
    with _bf16_autocast(c0.device, enabled=amp):
        v = prior(mix(c0_rep, e, s), s, text_h=th, text_mask=tm)
    return F.mse_loss(v.float(), e - c0_rep)


class UnifiedWrapper(nn.Module):
    """Single DDP forward covering Pass 1 (image + REPA) and optional Pass 2 (UnifiedPrior)."""

    def __init__(
        self,
        net: RevoSiTT2I,
        gate: PriorGate | None,
        k: int = 4,
        amp: bool = True,
        prior_drop_text: float = 0.1,
    ):
        super().__init__()
        self.net = net
        self.gate = gate
        self.prior = UnifiedPrior(net, gate) if gate is not None else None
        self.k = k
        self.amp = amp
        self.prior_drop_text = prior_drop_text

    def forward(
        self,
        z: torch.Tensor,
        t: torch.Tensor,
        th_drop: torch.Tensor,
        tm_drop: torch.Tensor,
        th_raw: torch.Tensor | None = None,
        tm_raw: torch.Tensor | None = None,
        c_in: torch.Tensor | None = None,
        c0: torch.Tensor | None = None,
    ):
        with _bf16_autocast(z.device, enabled=self.amp):
            v, zs = self.net(z, t, th_drop, tm_drop, c_in=c_in, return_zs=True)
        if self.prior is None:
            lp = z.new_zeros((), dtype=torch.float32)
        else:
            assert th_raw is not None and tm_raw is not None and c0 is not None
            lp = prior_loss(
                self.prior, c0.detach(), th_raw, tm_raw, self.k, self.amp, drop=self.prior_drop_text
            )
        return v.float(), zs.float(), lp


# ---------------------------------------------------------------- schedules
def lam_prior_at(st: int, lam1: float, ramp1: int, lam2: float, freeze: int, ramp2: int) -> float:
    if st < freeze:
        return lam1 * min(1.0, (st + 1) / max(1, ramp1))
    return lam1 + (lam2 - lam1) * min(1.0, (st - freeze) / max(1, ramp2))


def lr_dino_at(st: int, lr: float, warmup: int, ramp: int, freeze: int) -> float:
    if warmup <= st < freeze:
        return lr * min(1.0, (st - warmup + 1) / max(1, ramp))
    return 0.0


def gamma_at(st: int, freeze: int, ramp: int) -> float:
    return 1.0 if st < freeze else max(0.0, 1.0 - (st - freeze) / max(1, ramp))


def pf_prob_at(st: int, p: float, freeze: int, ramp: int) -> float:
    return p * min(1.0, max(0.0, (st - freeze) / max(1, ramp)))


def ema_decay_at(st: int, d: float) -> float:
    return min(d, (1.0 + st) / (10.0 + st))


# ---------------------------------------------------------------- Prior-Forcing & samplers
@torch.no_grad()
def prior_forcing(
    prior: UnifiedPrior,
    c0: torch.Tensor,
    text_h: torch.Tensor,
    text_mask: torch.Tensor,
    smin: float,
    smax: float,
    gen: torch.Generator,
    amp: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One-step EMA prior denoise from s ~ U(smin, smax), rescaled back to rms(c0)."""
    s = smin + (smax - smin) * torch.rand(c0.shape[0], device=c0.device, generator=gen)
    e = torch.randn(c0.shape, device=c0.device, generator=gen)
    cs = mix(c0.float(), e, s)
    with _bf16_autocast(c0.device, enabled=amp):
        v = prior(cs, s, text_h=text_h, text_mask=text_mask)
    c_hat = cs - s[:, None] * v.float()
    c_rms_before = rms(c_hat).mean()
    c_out = c_hat * rms(c0.float()) / rms(c_hat).clamp_min(1e-6)
    return c_out, c_rms_before


def ode_integrate(vel_fn, x: torch.Tensor, n: int, heun: bool = False) -> torch.Tensor:
    ts = torch.linspace(1.0, 0.0, n + 1, dtype=torch.float64).tolist()
    for idx, (a, b) in enumerate(zip(ts, ts[1:])):
        v = vel_fn(x, a)
        if heun and idx < n - 1:
            v = 0.5 * (v + vel_fn(x + (b - a) * v, b))
        x = x + (b - a) * v
    return x


@torch.no_grad()
def sample_cls(
    prior: UnifiedPrior,
    text_h: torch.Tensor,
    text_mask: torch.Tensor,
    noise: torch.Tensor,
    w: float = 1.0,
    n: int = 10,
    heun: bool = False,
    amp: bool = True,
    smax: float = 1.0,
) -> torch.Tensor:
    """Generate clean CLS tokens from text using KV-cached UnifiedPrior."""
    dev = noise.device
    m = noise.shape[0]
    th = text_h.to(dev)
    tm = text_mask.to(dev).bool()
    with _bf16_autocast(dev, enabled=amp):
        kv_c, pool_c, mask_c = prior.text(th, tm)
        if w != 1.0:
            null_h = torch.zeros_like(th)
            null_m = torch.zeros_like(tm)
            kv_u, pool_u, mask_u = prior.text(null_h, null_m)
            kv_all = [
                (torch.cat([kc, ku], dim=0), torch.cat([vc, vu], dim=0))
                for (kc, vc), (ku, vu) in zip(kv_c, kv_u)
            ]
            kv_cache = (kv_all, torch.cat([pool_c, pool_u], dim=0), torch.cat([mask_c, mask_u], dim=0))
        else:
            kv_cache = (kv_c, pool_c, mask_c)

    def vel(c: torch.Tensor, s: float) -> torch.Tensor:
        with _bf16_autocast(dev, enabled=amp):
            c_in = torch.cat([c, c], dim=0) if w != 1.0 else c
            s_t = torch.full((c_in.shape[0],), s, device=dev)
            v = prior(c_in, s_t, kv_cache=kv_cache).float()
        if w == 1.0:
            return v
        vc, vu = v.chunk(2, dim=0)
        return vc if s > smax + 1e-6 else (vu + w * (vc - vu))

    return ode_integrate(vel, noise.float(), n, heun=heun)


@torch.no_grad()
def sample_img(
    net: RevoSiTT2I,
    z: torch.Tensor,
    text_h: torch.Tensor,
    text_mask: torch.Tensor,
    c_cls: torch.Tensor | None = None,
    n: int = 50,
    heun: bool = False,
    w_img: float = 1.0,
    null_cls_mode: str = "same",
    amp: bool = True,
) -> torch.Tensor:
    """Integrate SiT-B/2 ODE from t=1 -> 0 (Euler-50 matches RAD Table 4)."""
    dev = z.device
    th = text_h.to(dev)
    tm = text_mask.to(dev).bool()
    if w_img != 1.0:
        th_all = torch.cat([th, torch.zeros_like(th)], dim=0)
        tm_all = torch.cat([tm, torch.zeros_like(tm)], dim=0)
        if net.use_cls:
            assert c_cls is not None
            if null_cls_mode == "zero":
                c_null = torch.zeros_like(c_cls)
            elif null_cls_mode == "same":
                c_null = c_cls
            else:
                raise ValueError(f"Unknown null_cls_mode: {null_cls_mode}")
            c_all = torch.cat([c_cls, c_null], dim=0)
        else:
            c_all = None
    else:
        th_all, tm_all, c_all = th, tm, c_cls

    def vel(x: torch.Tensor, t: float) -> torch.Tensor:
        with _bf16_autocast(dev, enabled=amp):
            x_in = torch.cat([x, x], dim=0) if w_img != 1.0 else x
            t_t = torch.full((x_in.shape[0],), t, device=dev)
            v = net(x_in, t_t, th_all, tm_all, c_in=c_all, return_zs=False).float()
        if w_img == 1.0:
            return v
        vc, vu = v.chunk(2, dim=0)
        return vu + w_img * (vc - vu)

    return ode_integrate(vel, z.float(), n, heun=heun)


# ---------------------------------------------------------------- held-out diagnostics
@torch.no_grad()
def val_img(
    net: RevoSiTT2I,
    x: torch.Tensor,
    text_h: torch.Tensor,
    text_mask: torch.Tensor,
    c0: torch.Tensor | None,
    dev: torch.device,
    amp: bool,
    noise=(0.1, 0.5, 0.9),
    modes=("clean", "noisy", "null"),
    bs: int = 32,
    seed: int = 77,
) -> dict[str, dict[str, float]]:
    if not net.use_cls:
        modes = ("clean",)
    out: dict[str, dict[str, float]] = {}
    for mode in modes:
        gen = torch.Generator(device=dev).manual_seed(seed)
        per_t: dict[str, float] = {}
        for nl in noise:
            tot, cnt = 0.0, 0
            for i in range(0, len(x), bs):
                a = x[i : i + bs].to(dev).float()
                th = text_h[i : i + bs].to(dev)
                tm = text_mask[i : i + bs].to(dev).bool()
                e = torch.randn(a.shape, device=dev, generator=gen)
                t = torch.full((len(a),), float(nl), device=dev)
                z = mix(a, e, t)
                if net.use_cls:
                    assert c0 is not None
                    c = c0[i : i + bs].to(dev).float()
                    ec = torch.randn(c.shape, device=dev, generator=gen)
                    c_in = {"clean": c, "noisy": mix(c, ec, t), "null": ec}[mode]
                else:
                    c_in = None
                with _bf16_autocast(dev, enabled=amp):
                    vp = net(z, t, th, tm, c_in=c_in, return_zs=False).float()
                tot += float(F.mse_loss(vp, e - a, reduction="sum").item()) / (a.numel() / len(a))
                cnt += len(a)
            per_t[f"{nl:g}"] = sig(tot / max(cnt, 1))
        per_t["mean"] = sig(sum(per_t.values()) / len(per_t))
        out[mode] = per_t
    return out


@torch.no_grad()
def val_prior(
    prior: UnifiedPrior,
    c0: torch.Tensor,
    text_h: torch.Tensor,
    text_mask: torch.Tensor,
    dev: torch.device,
    amp: bool,
    k: int = 4,
    bs: int = 32,
    seed: int = 88,
) -> float:
    gen = torch.Generator(device=dev).manual_seed(seed)
    tot, cnt = 0.0, 0
    for i in range(0, len(c0), bs):
        c = c0[i : i + bs].to(dev).float().detach()
        th = text_h[i : i + bs].to(dev)
        tm = text_mask[i : i + bs].to(dev).bool()
        tot += float(prior_loss(prior, c, th, tm, k=k, amp=amp, drop=0.0, gen=gen).item()) * len(c)
        cnt += len(c)
    return sig(tot / max(cnt, 1))


def grad_ratio(
    net: RevoSiTT2I,
    prior: UnifiedPrior,
    x: torch.Tensor,
    text_h: torch.Tensor,
    text_mask: torch.Tensor,
    c0: torch.Tensor,
    gamma: float,
    k: int,
    dev: torch.device,
    amp: bool,
    bs: int = 16,
    seed: int = 99,
) -> dict[str, float]:
    ps = [p for b in net.blocks for p in b.parameters()]
    gi = [torch.zeros_like(p) for p in ps]
    gp = [torch.zeros_like(p) for p in ps]
    gen = torch.Generator(device=dev).manual_seed(seed)
    n = 0
    with torch.enable_grad():
        for i in range(0, len(x), bs):
            a = x[i : i + bs].to(dev).float()
            th = text_h[i : i + bs].to(dev)
            tm = text_mask[i : i + bs].to(dev).bool()
            c = c0[i : i + bs].to(dev).float().detach()
            m = len(a)
            t = torch.rand(m, device=dev, generator=gen)
            e = torch.randn(a.shape, device=dev, generator=gen)
            ec = torch.randn(c.shape, device=dev, generator=gen)
            with _bf16_autocast(dev, enabled=amp):
                vp = net(mix(a, e, t), t, th, tm, c_in=mix(c, ec, gamma * t), return_zs=False).float()
            l_img = F.mse_loss(vp, e - a)
            for acc, g in zip(gi, torch.autograd.grad(l_img, ps, allow_unused=True)):
                if g is not None:
                    acc.add_(g, alpha=m)
            l_pri = prior_loss(prior, c, th, tm, k=k, amp=amp, drop=0.0, gen=gen)
            for acc, g in zip(gp, torch.autograd.grad(l_pri, ps, allow_unused=True)):
                if g is not None:
                    acc.add_(g, alpha=m)
            n += m

    def _dot(A, B):
        if dev.type == "mps":
            return float(sum((p * q).sum().item() for p, q in zip(A, B)))
        return float(sum((p.double() * q.double()).sum().item() for p, q in zip(A, B)))

    ii, pp, ip = _dot(gi, gi), _dot(gp, gp), _dot(gi, gp)
    return {
        "grad_norm_img": sig((ii ** 0.5) / max(n, 1)),
        "grad_norm_prior": sig((pp ** 0.5) / max(n, 1)),
        "grad_ratio_raw": sig((pp / max(ii, 1e-30)) ** 0.5),
        "grad_cos": round(ip / max((ii * pp) ** 0.5, 1e-30), 4),
    }
