#!/usr/bin/env python3
"""Decode the two evaluation image sets once, at 224 px (DINOv2) and 256 px (SigLIP2), before several processes need them."""
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import safetensors.torch  # noqa: F401
from diffusers import AutoencoderKL

from train_reg_vreg import SD_VAE_DEC_REPO, SD_VAE_DEC_REV, SD_VAE_SCALE

E = Path(sys.argv[1])
todo = [(s, k, n, z) for s, k, n in (("val_2048_latents.pt", "x0", "val_2048"), ("imagenette500_probe.pt", "z0", "in500")) for z in (224, 256)
        if not (E / f"{n}_rgb{z}_u8.pt").is_file()]
if todo:
    vae = AutoencoderKL.from_pretrained(SD_VAE_DEC_REPO, revision=SD_VAE_DEC_REV, use_safetensors=True).cuda().eval().requires_grad_(False)
for src, key, name, size in todo:
    out = []
    with torch.no_grad():
        for zb in torch.load(E / src, map_location="cpu", weights_only=True)[key].float().split(32):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                im = ((vae.decode(zb.cuda() / SD_VAE_SCALE).sample.float() + 1) / 2).clamp(0, 1)
            if size != 256:
                im = F.interpolate(im, size=(size, size), mode="bicubic", align_corners=False).clamp(0, 1)
            out.append((im * 255).round().to(torch.uint8).cpu())
    dst = E / f"{name}_rgb{size}_u8.pt"
    tmp = dst.with_name(dst.name + f".{os.getpid()}.tmp")
    torch.save(torch.cat(out).contiguous(), tmp)
    os.replace(tmp, dst)
    print("[cache]", dst)
print("[cache OK]")
