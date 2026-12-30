"""ADM-suite metrics (FID, sFID, IS, Precision, Recall) on GPU with the PyTorch port of the
same TF Inception graph (NVIDIA inception-2015-12-05.pt). Mirrors guided-diffusion/evaluations/evaluator.py.
Use on RTX 50xx, where the TensorFlow evaluator cannot launch kernels (selected by ADM_BACKEND, see env.sh).
usage: python adm_torch.py --model inception-2015-12-05.pt --ref VIRTUAL_imagenet256_labeled.npz \
          --samples a.npz [b.npz ...] --n 50000 10000 --out res.json
"""
import argparse, json, os, time
import numpy as np, torch, torch.nn.functional as F
from scipy import linalg

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
dev = "cuda"


def load_model(p):
    m = torch.jit.load(p, map_location=dev).eval()
    return m, m.layers, m.output.weight


@torch.no_grad()
def features(model, imgs, bs=0):
    """imgs uint8 NHWC -> pool (N,2048) f64, spatial (N,2023) f64, softmax (N,1008) f64."""
    if bs <= 0:
        bs = 250 if (torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory >= 75 * 1024**3) else 100
    m, L, W = model
    names = [n for n, _ in L.named_children()]
    pool, spat, prob = [], [], []
    for i in range(0, len(imgs), bs):
        x = torch.from_numpy(np.ascontiguousarray(imgs[i:i + bs])).to(dev).permute(0, 3, 1, 2).float()
        B, C, H, Wd = x.shape
        th = torch.eye(2, 3, device=dev)
        th[0, 2] += th[0, 0] / Wd - th[0, 0] / 299
        th[1, 2] += th[1, 1] / H - th[1, 1] / 299
        g = F.affine_grid(th[None].repeat(B, 1, 1), [B, C, 299, 299], align_corners=False)
        h = (F.grid_sample(x, g, "bilinear", "border", align_corners=False) - 128) / 128
        for n in names:
            mod = getattr(L, n)
            if n == "mixed_6":
                s = mod.conv(h)[:, :7].permute(0, 2, 3, 1).reshape(B, -1)  # TF NHWC order
            h = mod(h)
        f = h.reshape(-1, 2048)
        if i == 0:  # sanity: same as the scripted forward
            ref = m(x, return_features=True)
            assert (ref - f).abs().max() < 5e-3, (ref - f).abs().max()  # float32 kernel noise is ~5e-4 on torch 2.14
        pool.append(f.double().cpu()); spat.append(s.double().cpu())
        prob.append(F.softmax(f @ W.T, 1).double().cpu())
    return torch.cat(pool).numpy(), torch.cat(spat).numpy(), torch.cat(prob).numpy()


def fid(mu1, s1, mu2, s2, eps=1e-6):  # evaluator.FIDStatistics.frechet_distance
    diff = mu1 - mu2
    covmean = linalg.sqrtm(s1.dot(s2))  # newer scipy: no disp argument
    covmean = covmean[0] if isinstance(covmean, tuple) else covmean
    if not np.isfinite(covmean).all():
        off = np.eye(s1.shape[0]) * eps
        covmean = linalg.sqrtm((s1 + off).dot(s2 + off))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff.dot(diff) + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))


def inception_score(p, split=5000):
    sc = []
    for i in range(0, len(p), split):
        q = p[i:i + split]
        kl = q * (np.log(q) - np.log(q.mean(0, keepdims=True)))
        sc.append(np.exp(kl.sum(1).mean()))
    return float(np.mean(sc))


def _dist(u, v):  # DistanceBlock: fp16, fall back to fp32 if not finite
    def d(a, b):
        return torch.clamp((a * a).sum(1)[:, None] - 2 * a @ b.T + (b * b).sum(1)[None], min=0)
    r = d(u.half(), v.half())
    return r.float() if torch.isfinite(r).all() else d(u.float(), v.float())


@torch.no_grad()
def radii(f, k=3, rb=2000):
    f = torch.from_numpy(f).float().to(dev)
    return torch.cat([_dist(f[i:i + rb], f).kthvalue(k + 1, 1).values for i in range(0, len(f), rb)])


@torch.no_grad()
def frac_in(ev, ref, r_ref, rb=2000):
    ev = torch.from_numpy(ev).float().to(dev); ref = torch.from_numpy(ref).float().to(dev)
    hit = [(_dist(ev[i:i + rb], ref) <= r_ref[None]).any(1) for i in range(0, len(ev), rb)]
    return float(torch.cat(hit).float().mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--ref", required=True)
    ap.add_argument("--samples", nargs="+", required=True)
    ap.add_argument("--n", type=int, nargs="+", default=[0], help="0 = all"); ap.add_argument("--out")
    ap.add_argument("--ref-cache", help="cache .npy of reference pool features")
    ap.add_argument("--adm-print", action="store_true", help="print results in evaluator.py format")
    a = ap.parse_args()
    t0 = time.time(); model = load_model(a.model)
    R = np.load(a.ref)
    if a.ref_cache and os.path.isfile(a.ref_cache):
        rp = np.load(a.ref_cache)
    else:
        rp, _, _ = features(model, R["arr_0"])
        if a.ref_cache:
            os.makedirs(os.path.dirname(a.ref_cache) or ".", exist_ok=True)
            tmp = f"{a.ref_cache}.{os.getpid()}.npy"  # four workers may get here together
            np.save(tmp, rp); os.replace(tmp, a.ref_cache)
    imgs = np.concatenate([np.load(s)["arr_0"] for s in a.samples])
    a.n = [n or len(imgs) for n in a.n]
    print("loaded", imgs.shape, f"{time.time() - t0:.0f}s", flush=True)
    P, S, Q = features(model, imgs[:max(a.n)])
    print("features", f"{time.time() - t0:.0f}s", flush=True)
    r_cache = f"{a.ref_cache}.radii.npy" if a.ref_cache else ""
    if r_cache and os.path.isfile(r_cache):
        rr = torch.from_numpy(np.load(r_cache)).to(dev)
    else:
        rr = radii(rp)
        if r_cache:
            tmp_r = f"{r_cache}.{os.getpid()}.npy"
            np.save(tmp_r, rr.detach().cpu().numpy()); os.replace(tmp_r, r_cache)
    res = {}
    for n in a.n:
        p, s, q = P[:n], S[:n], Q[:n]
        rs = radii(p)
        res[f"n{n}"] = dict(
            fid=fid(p.mean(0), np.cov(p, rowvar=False), R["mu"], R["sigma"]),
            sfid=fid(s.mean(0), np.cov(s, rowvar=False), R["mu_s"], R["sigma_s"]),
            inception_score=inception_score(q),
            precision=frac_in(p, rp, rr), recall=frac_in(rp, p, rs))
        print(n, res[f"n{n}"], f"{time.time() - t0:.0f}s", flush=True)
    res["seconds"] = time.time() - t0
    if a.out:
        open(a.out, "w").write(json.dumps(res, indent=1))
    if a.adm_print:
        r = res[f"n{a.n[-1]}"]
        print(f"Inception Score: {r['inception_score']}\nFID: {r['fid']}\nsFID: {r['sfid']}\n"
              f"Precision: {r['precision']}\nRecall: {r['recall']}\nEVALUATOR: torch-inception-2015-12-05 (GPU)", flush=True)


if __name__ == "__main__":
    main()
