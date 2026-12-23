"""Within-class diversity with an encoder no method was trained against: CLIP ViT-B/16 (OpenAI weights through timm)."""
import numpy as np, torch
import torch.nn.functional as F


class Clip:
    NAME = "vit_base_patch16_clip_224.openai"

    def __init__(self):
        import timm
        self.m = timm.create_model(self.NAME, pretrained=True).cuda().eval().requires_grad_(False)
        c = timm.data.resolve_model_data_config(self.m)
        self.mean, self.std = (torch.tensor(c[k], device="cuda").view(1, 3, 1, 1) for k in ("mean", "std"))

    @torch.no_grad()
    def __call__(self, u8_nhwc):
        out = []
        for i in range(0, len(u8_nhwc), 250):
            x = torch.as_tensor(np.asarray(u8_nhwc[i:i + 250])).cuda().permute(0, 3, 1, 2).float() / 255
            x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out.append(self.m((x - self.mean) / self.std).float())
        return F.normalize(torch.cat(out), dim=1).cpu()


def stats(f, y):
    """Mean over classes of the pairwise cosine distance and of the Vendi score (effective number of distinct images)."""
    d, v = [], []
    for k in y.unique():
        g = f[y == k].double(); n = len(g)
        if n < 3:
            continue
        K = g @ g.T
        d.append(float((n - K.diagonal().sum() + (K.diagonal().sum() - K.sum()) + n * n - n) / (n * n - n)))
        e = torch.linalg.eigvalsh(K / n).clamp_min(1e-12); v.append(float(torch.exp(-(e * e.log()).sum())))
    return {"div_clip_pairdist": float(np.mean(d)), "div_clip_vendi": float(np.mean(v))}
