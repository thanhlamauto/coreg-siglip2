#!/usr/bin/env python3
"""Best-of-N test-time scaling for CoREG (Euler) with a supervised verifier.

Prompt p = class p % 1000 (default 3000 prompts: 3 per class). Candidate j of prompt p uses noise id p + 100000 j, so candidate 0 is the ordinary
sample p of the FID protocol and the candidate sets are nested: N=1 in N=4 in N=16 in N=64. Selection = largest log p(y|image) under
ConvNeXt-B (ImageNet-1K, supervised). Quality is reported with the ADM evaluator plus a held-out classifier of another family (DeiT3-B)
that never takes part in the selection. Cost = N x denoiser evaluations per sample (decoder and verifier calls: N each).
The verifier sees the class label, so IS and FID gains partly reflect class fidelity; recall and within-class diversity show the price.
"""
import argparse, json, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
import p31_common as pc

NS = (1, 4, 16, 64)


def load(a):
    """-> sample(idx) -> (latents, denoiser evaluations per sample), vae repo, vae scale"""
    ck = pc.load_ckpt(a.checkpoint); assert int(ck["steps"]) == a.step
    vel = pc.Velocity(torch.compile(pc.build_sit(a.repa_dir, ck["ema"])))
    def f(idx):
        x = noise(idx, (4, 32, 32), pc.NOISE_SEED); c = noise(idx, (768,), pc.CLS_NOISE_SEED); vel.reset()
        return pc.euler(vel, x, c, pc.labels_for(idx % 100000).cuda(), a.nfe)[0].float(), vel.net_evals
    return f, (pc.SD_VAE_DEC_REPO, pc.SD_VAE_DEC_REV), pc.SD_VAE_SCALE


def noise(idx, shape, seed): return pc.per_index_noise(idx, shape, seed).cuda()


class Scorer:
    def __init__(self, name):
        import timm
        self.m = torch.compile(timm.create_model(name, pretrained=True).cuda().eval().requires_grad_(False)); c = timm.data.resolve_model_data_config(self.m._orig_mod)
        self.r = round(224 / c["crop_pct"]); self.mean, self.std = (torch.tensor(c[k]).cuda().view(1, 3, 1, 1) for k in ("mean", "std"))
    def __call__(self, im, y):
        x = F.interpolate(im, size=(self.r, self.r), mode="bicubic", antialias=True, align_corners=False).clamp(0, 1); o = (self.r - 224) // 2
        with torch.autocast("cuda", dtype=torch.bfloat16): lg = self.m((x[:, :, o:o + 224, o:o + 224] - self.mean) / self.std)
        lp = lg.float().log_softmax(1); return lp.gather(1, y[:, None])[:, 0], lp.argmax(1) == y


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="coreg", choices=("coreg",)); ap.add_argument("--nfe", type=int, required=True)
    ap.add_argument("--checkpoint"); ap.add_argument("--step", type=int, default=0); ap.add_argument("--tag", required=True)
    ap.add_argument("--prompts", type=int, default=3000); ap.add_argument("--nmax", type=int, default=64); ap.add_argument("--per-batch", type=int, default=8)
    ap.add_argument("--out", required=True); ap.add_argument("--repa-dir"); ap.add_argument("--gd-dir"); ap.add_argument("--adm-dir"); ap.add_argument("--adm-python"); ap.add_argument("--adm-cache"); ap.add_argument("--no-adm", action="store_true")
    a = ap.parse_args(); out = Path(a.out) / a.tag; out.mkdir(parents=True, exist_ok=True)
    if (out / "result.json").is_file(): return
    P, K = a.prompts, a.nmax; ns = [n for n in NS if n <= K]; sample, (repo, rev), scale = load(a)
    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained(repo, revision=rev, use_safetensors=True).cuda().eval().requires_grad_(False); vae.decoder.to(memory_format=torch.channels_last); dec = torch.compile(vae.decode)
    sel, held = Scorer("convnext_base.fb_in1k"), Scorer("deit3_base_patch16_224.fb_in1k")
    best = {n: np.zeros((P, 256, 256, 3), np.uint8) for n in ns}; pick = {n: np.zeros(P, np.int64) for n in ns}
    S, H, T = (np.zeros((P, K), np.float32) for _ in range(3)); evals = set(); t0 = time.time()
    for p0 in range(0, P, a.per_batch):
        ps = np.arange(p0, min(p0 + a.per_batch, P)); idx = (ps[:, None] + 100000 * np.arange(K)[None]).reshape(-1)
        full = a.per_batch * K; pad = np.resize(idx, full); z, ne = sample(pad); evals.add(ne); u8, s, h, t = [], [], [], []; y = pc.labels_for(pad % 100000).cuda()
        for zz, yy in zip(z.split(64), y.split(64)):
            with torch.autocast("cuda", dtype=torch.float16): im = dec((zz / scale).to(memory_format=torch.channels_last)).sample
            im = (im.float() + 1) / 2; assert torch.isfinite(im).all(); q = (im.clamp(0, 1) * 255).to(torch.uint8); u8.append(q); fl = q.float() / 255
            s1, _ = sel(fl, yy); h1, t1 = held(fl, yy); s.append(s1); h.append(h1); t.append(t1)
        n = len(ps); cut = lambda l: torch.cat(l)[:n * K].view(n, K); s, h, t = cut(s), cut(h), cut(t).float(); u8 = torch.cat(u8)
        S[ps], H[ps], T[ps] = s.cpu().numpy(), h.cpu().numpy(), t.cpu().numpy()
        for k in ns:
            j = s[:, :k].argmax(1); pick[k][ps] = j.cpu().numpy()
            best[k][ps] = u8[torch.arange(n, device="cuda") * K + j].permute(0, 2, 3, 1).cpu().numpy()
        if p0 // a.per_batch % 25 == 0: pc.log(f"{a.tag} {p0 + n}/{P} prompts, {(p0 + n) * K / (time.time() - t0):.0f} img/s")
    gen_s = time.time() - t0; assert len(evals) == 1; ne = evals.pop(); np.savez_compressed(out / "scores.npz", selector=S, heldout=H, heldout_top1=T, **{f"pick{k}": v for k, v in pick.items()})
    del vae, dec, sel, held, sample; torch.cuda.empty_cache()
    from p31_evaluate import diversity
    enc = pc.EncoderStack("cuda", None); r = np.arange(P); y = torch.arange(P) % 1000
    rows = []
    for k in ns:
        fe = torch.cat([enc.encode(pc.u8_256_to_224(best[k][i:i + 500]))["frozen"] for i in range(0, P, 500)])
        rows.append({"tag": a.tag, "model": a.model, "step": a.step, "nfe": a.nfe, "N": k, "prompts": P, "denoiser_evals_per_image": ne * k, "decoder_calls": k, "verifier_calls": k,
                     "selector_logp": float(S[r, pick[k]].mean()), "heldout_logp": float(H[r, pick[k]].mean()), "heldout_top1": float(T[r, pick[k]].mean()), **diversity(fe, y)})
        pc.save_grid(best[k][:64], out / f"grid_N{k}.png")
    del enc; torch.cuda.empty_cache()
    if not a.no_adm:
        pc.write_json(out / "rows_before_adm.json", rows); fs = {k: out / f"N{k}" / "samples.npz" for k in ns}
        for k, f in fs.items(): f.parent.mkdir(exist_ok=True); np.savez(f, arr_0=best[k], arr_1=np.arange(P) % 1000)  # kept if ADM fails
        for row in rows:
            f = fs[row["N"]]
            row.update(pc.run_adm(a.adm_python, a.gd_dir, a.adm_dir, f, Path(a.adm_cache))); f.unlink(); pc.log("[bon] " + json.dumps(row))
    pc.write_json(out / "result.json", {"rows": rows, "gen_s": round(gen_s), "img_per_s": P * K / gen_s})
    pc.log(f"[bon DONE] {a.tag} {gen_s:.0f}s")


if __name__ == "__main__": main()
