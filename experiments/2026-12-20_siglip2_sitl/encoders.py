"""P3.3 semantic encoders: DINOv2-B/14 (CLS token) and SigLIP2-B/16-256 (MAP head). Both give 16x16 patch tokens of width 768.

SigLIP2 notes (checked numerically against google/siglip2-base-patch16-256, transformers SiglipVisionModel):
  * timm builds this model with exact GELU, Google's weights use the tanh approximation. With act_layer="gelu_tanh" patch tokens and the
    pooled token are identical to Google's `last_hidden_state` / `pooler_output`; without it they are off by about 1 %.
  * there is no CLS token. The semantic endpoint is the MAP-head output before any L2 normalisation.
  * input is 256 px, mean = std = 0.5 (DINOv2: 224 px, ImageNet statistics).
  * the raw pooled token is about 4x smaller than the DINOv2 CLS token (see MATCH_SCALE).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

SPECS = {
    "dinov2": dict(label="DINOv2-B/14", timm="vit_base_patch14_dinov2.lvd142m", size=224, prefix=1, kw=dict(img_size=224, dynamic_img_size=True)),
    "siglip2": dict(label="SigLIP2-B/16-256", timm="vit_base_patch16_siglip_256.v2_webli", size=256, prefix=0, kw=dict(act_layer="gelu_tanh")),
}
# Fixed constants c = MATCH_SCALE * encoder_token. Semantic flow matching mixes c with unit Gaussian noise, so the token's RMS sets its
# signal-to-noise ratio. This is one number, the same for every image and never updated; it is NOT the reference-RMS scale control of
# CoREG-SC. --sem-scale 1 trains on the raw token.
MATCH_SCALE = {"dinov2": 1.0, "siglip2": 4.12}  # 1.7110 / 0.4153, measured on val_2048


def load_encoder(name: str, dev) -> tuple[nn.Module, torch.Tensor, torch.Tensor]:
    import timm

    s = SPECS[name]
    m = timm.create_model(s["timm"], pretrained=True, num_classes=0, **s["kw"])
    assert int(m.num_prefix_tokens) == s["prefix"] and len(m.blocks) == 12 and m.embed_dim == 768, name
    assert (m.attn_pool is not None) == (name == "siglip2"), f"{name}: unexpected pooling head"
    c = timm.data.resolve_model_data_config(m)
    mean, std = (torch.tensor(c[k], device=dev, dtype=torch.float32).view(1, 3, 1, 1) for k in ("mean", "std"))
    return m.eval().requires_grad_(False).to(dev), mean, std


def preprocess(u8: torch.Tensor, mean: torch.Tensor, std: torch.Tensor, size: int) -> torch.Tensor:
    """uint8 NCHW -> normalised float at the encoder's input size (same bicubic call as the P2.2/P3.1 DINO path)."""
    x = u8.float() / 255.0
    if x.shape[-1] != size or x.shape[-2] != size:
        x = F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False)
    return (x - mean) / std


class FrozenPatchTeacher(nn.Module):
    """A complete frozen encoder that only supplies REPA patch targets (arm S2: DINOv2 teacher, SigLIP2 semantic token)."""

    def __init__(self, enc: nn.Module, prefix: int):
        super().__init__()
        self.enc, self.prefix = enc, prefix

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.enc.forward_features(x)[:, self.prefix:]


def pool_attention(pool: nn.Module, h: torch.Tensor) -> torch.Tensor:
    """Attention weights (B, heads, 256) of the SigLIP MAP head's latent query over the patch tokens h (after the final norm)."""
    B, N, _ = h.shape
    q = pool.q_norm(pool.q(pool.latent.expand(B, -1, -1)).reshape(B, 1, pool.num_heads, -1).transpose(1, 2))
    k = pool.k_norm(pool.kv(h).reshape(B, N, 2, pool.num_heads, -1).permute(2, 0, 3, 1, 4)[0])
    return ((q.float() @ k.float().transpose(-2, -1)) / q.shape[-1] ** 0.5).softmax(-1)[:, :, 0]


def cls_attention(block: nn.Module, h: torch.Tensor) -> torch.Tensor:
    """CLS-to-patch attention (B, heads, 256) of one DINOv2 block for its input h, renormalised over the patches."""
    a = block.attn
    x = block.norm1(h)
    B, N, _ = x.shape
    q, k, _ = a.qkv(x).reshape(B, N, 3, a.num_heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
    w = ((a.q_norm(q)[:, :, :1].float() @ a.k_norm(k).float().transpose(-2, -1)) / q.shape[-1] ** 0.5).softmax(-1)[:, :, 0, 1:]
    return w / w.sum(-1, keepdim=True)
