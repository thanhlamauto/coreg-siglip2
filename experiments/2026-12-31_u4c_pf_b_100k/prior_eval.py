"""Token files (z = 4 x 192, stored flat), validation velocity losses and latency for one checkpoint (EMA weights).
    prior_eval.py sample  CKPT OUTDIR N NAME...     NAME: w1 | w1p35 | w1p5 | w1p75 (Heun-20), w1p75e50 (Euler-50)
    prior_eval.py valloss CKPT OUT_JSONL
    prior_eval.py latency CKPT OUT_JSONL            run it on an idle GPU
"""
import json, os, re, sys, time
from pathlib import Path
import torch
import online_prior as P
from eval_unified import _extract_evolved_c0, _load_sit_from_ckpt
from unified import load_unified_prior

mode, ck = sys.argv[1], Path(sys.argv[2]); dev = torch.device("cuda"); REPA = os.environ["REPA_DIR"]
amp = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
step = int(torch.load(ck, map_location="cpu", weights_only=False, mmap=True)["steps"])


def write(p, rec):
    with open(p, "a") as f: f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


@torch.no_grad()
def sample(m, y, w, n, heun, bs=2048):
    """The noise of sample k depends only on k, so the first 10K rows of a 50K file are the 10K file."""
    out, T = [], torch.linspace(1, 0, n + 1, dtype=torch.float64).tolist()
    for i in range(0, len(y), bs):
        yy = y[i:i + bs].to(dev); null = torch.full_like(yy, 1000)
        c = torch.stack([torch.randn(m.cls_dim, generator=torch.Generator().manual_seed(P.STAGE2C_GEN_SEED + k)) for k in range(i, i + len(yy))]).to(dev).double()
        def V(c, a):
            t = torch.full((len(yy),), a, device=dev); v = m(c.float(), t, yy).double()
            if w != 1: u = m(c.float(), t, null).double(); v = u + w * (v - u)
            return v
        for k, (a, b) in enumerate(zip(T, T[1:])):
            v = V(c, a)
            if heun and k < n - 1: v = (v + V(c + (b - a) * v, b)) / 2
            c = c + (b - a) * v
        out.append(c.float().cpu())
    return torch.cat(out)


if mode == "sample":
    O, N = Path(sys.argv[3]), int(sys.argv[4]); O.mkdir(parents=True, exist_ok=True); todo = []
    for name in sys.argv[5:]:
        p = O / f"{name}.pt"
        if not p.is_file() or len(torch.load(p, map_location="cpu", weights_only=True)["y"]) < N: todo.append(name)
    if todo:
        m = load_unified_prior(ck, REPA, dev); m.compile(); y = torch.arange(N) % 1000
    for name in todo:
        w, h = re.fullmatch(r"w([\dp]+?)(e50)?", name).groups(); w = float(w.replace("p", "."))
        c = sample(m, y, w, 50 if h else 20, not h); assert torch.isfinite(c).all()
        torch.save(dict(c0=c, y=y, cfg_scale=w), O / f".{name}.tmp"); os.replace(O / f".{name}.tmp", O / f"{name}.pt"); print("CLS", name, N, P.dist_stats(c[:10_000], y[:10_000]) if N >= 10_000 else "", flush=True)

elif mode == "valloss":   # clean real CLS (alpha = inf) and pure-noise CLS on the fixed 2048 validation images
    E = Path(os.environ["EVAL_DIR"]); vb = torch.load(E / "val_2048_latents.pt", map_location="cpu", weights_only=True); rgb = torch.load(E / "val_2048_rgb224_u8.pt", map_location="cpu", weights_only=True)
    c0, _ = _extract_evolved_c0(ck, rgb, dev); net, _, _ = _load_sit_from_ckpt(ck, REPA, dev); ec = torch.randn(c0.shape, generator=torch.Generator().manual_seed(2_234_567)); r = {"step": step, "clean": {}, "null": {}}
    with torch.no_grad(), amp():
        for t in (0.25, 0.55, 0.75, 0.95):
            for k, cc in (("clean", c0), ("null", ec)):
                s = 0.0
                for i in range(0, 2048, 256):
                    a, e = vb["x0"][i:i + 256].to(dev).float(), vb["eps"][i:i + 256].to(dev).float()
                    v, _, _ = net((1 - t) * a + t * e, torch.full((len(a),), t, device=dev), vb["y"][i:i + 256].to(dev).long(), cls_token=cc[i:i + 256].to(dev), return_proj=False, compute_v_cls=False)
                    s += float((v.float() - e + a).pow(2).mean()) * len(a)
                r[k][str(t)] = round(s / 2048, 5)
    r["val_loss_prior"] = round(P.eval_prior_val_loss(load_unified_prior(ck, REPA, dev), c0, vb["y"].long(), device=dev), 5); write(sys.argv[3], r)

elif mode == "latency":   # without the VAE
    m = load_unified_prior(ck, REPA, dev); m.compile(); net, _, _ = _load_sit_from_ckpt(ck, REPA, dev); net.compile(); r = {"step": step, "gpu": torch.cuda.get_device_name()}
    @torch.no_grad()
    def prior(bs, n, heun):
        c = torch.randn(bs, m.cls_dim, device=dev); y = torch.arange(bs, device=dev); yy = torch.cat([y, torch.full_like(y, 1000)]); g = torch.linspace(1, 0, n + 1).tolist(); T = [torch.full((2 * bs,), t, device=dev) for t in g]
        def V(c, k):
            a, u = m(torch.cat([c, c]), T[k], yy).chunk(2); return u + 1.75 * (a - u)
        for k in range(n):
            v = V(c, k)
            if heun and k < n - 1: v = (v + V(c + (g[k + 1] - g[k]) * v, k + 1)) / 2
            c = c + (g[k + 1] - g[k]) * v
    @torch.no_grad()
    def img(bs, K):
        x = torch.randn(bs, 4, 32, 32, device=dev); c = torch.randn(bs, m.cls_dim, device=dev); y = torch.arange(bs, device=dev)
        for k in range(K): x = x - 0.1 * net(x, torch.full((bs,), 1 - k / 10, device=dev), y, cls_token=c, return_proj=False, compute_v_cls=False)[0]
    with amp():
        for bs in (64, 1):
            for n, f in (("prior_euler50_cfg", lambda: prior(bs, 50, False)), ("prior_heun20_cfg", lambda: prior(bs, 20, True)), ("sit_1step", lambda: img(bs, 1)), ("sit_euler10", lambda: img(bs, 10))):
                for _ in range(3): f()
                q = []
                for _ in range(12): torch.cuda.synchronize(); a = time.perf_counter(); f(); torch.cuda.synchronize(); q.append((time.perf_counter() - a) * 1e3)
                r[f"{n}_bs{bs}_ms"] = round(sorted(q)[6], 2)
    for bs in (64, 1): r[f"prior_heun20_cfg_in_sit_steps_bs{bs}"] = round(r[f"prior_heun20_cfg_bs{bs}_ms"] / r[f"sit_1step_bs{bs}_ms"], 2)
    write(sys.argv[3], r)
else:
    sys.exit(__doc__)
