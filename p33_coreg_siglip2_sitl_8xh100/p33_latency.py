#!/usr/bin/env python3
"""Wall-clock sampling latency: median over repeats, compiled network, bf16, CUDA-synchronised. The GPU is used by this job only."""
import argparse
import statistics
import time
from pathlib import Path

import torch
import safetensors.torch  # noqa: F401
from diffusers import AutoencoderKL

import p31_common as pc
from common import load_module

ap = argparse.ArgumentParser()
for k in ("run", "checkpoint", "repa-dir", "reg-dir", "out"):
    ap.add_argument("--" + k, required=True)
ap.add_argument("--quick", action="store_true")
a = ap.parse_args()


def med(fn, n):
    fn()
    r = []
    for _ in range(n):
        torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        r.append(1000 * (time.perf_counter() - t))
    return statistics.median(r)


net = torch.compile(pc.build_sit(a.repa_dir, pc.load_ckpt(a.checkpoint)["ema"]))
reg = load_module("official_reg_sampler", Path(a.reg_dir) / "samplers.py")
vae = AutoencoderKL.from_pretrained(pc.SD_VAE_DEC_REPO, revision=pc.SD_VAE_DEC_REV, use_safetensors=True).cuda().eval().requires_grad_(False)
rows = []
with torch.no_grad():
    for B in (1, 64):
        x, c, y = torch.randn(B, 4, 32, 32).cuda(), torch.randn(B, 768).cuda(), torch.arange(B).cuda()

        def dec():
            with torch.autocast("cuda", dtype=torch.float16):
                vae.decode(x)
        d = med(dec, 3 if a.quick else 10)
        for sv, n, al, cfg in (("euler", 3, 1, 1), ("euler", 5, 1, 1), ("euler", 15, 1, 1), ("unipc", 3, 1, 1), ("unipc", 5, 1, 1), ("unipc", 5, 2, 1), ("euler", 5, 1, 2.3), ("euler", 250, 1, 1), ("sde", 250, 1, 1)):
            if a.quick and n > 5:
                continue
            v = pc.Velocity(net, cfg, 0.0, 0.85 if cfg > 1 else 1.0)

            def run():
                v.reset()
                if sv == "euler":
                    pc.euler(v, x, c, y, n)
                elif sv == "unipc":
                    pc.unipc2(v, x, c, y, n, alpha=float(al))
                else:
                    pc.sde250(v, reg, x, c, y, seed=0)
            ms = med(run, 2 if n == 250 else 3 if a.quick else 15)
            rows.append({"config": f"{sv} {n}" + (f" α={al}" if al != 1 else "") + (f" CFG {cfg}" if cfg > 1 else ""), "batch": B, "sampler_ms": ms, "decode_ms": d, "images_per_s": 1000 * B / (ms + d), "forwards": v.net_evals})
            pc.log(str(rows[-1]))
pc.write_json(Path(a.out), {"run": a.run, "gpu": torch.cuda.get_device_name(), "rows": rows})
