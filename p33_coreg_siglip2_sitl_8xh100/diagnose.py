"""Checkpoint-independent diagnostics for all four arms. No training or optimizer update."""
import argparse
import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL

import diagnostics_legacy as d
import p31_common as pc
from common import build_model, infer_sit_size, publish, sha256
from train_reg_vreg import (
    SD_VAE_DEC_REPO,
    SD_VAE_DEC_REV,
    SD_VAE_SCALE,
    strip_sd_keys,
)

IMAGENETTE_IN1K_CLASSES = (0, 217, 482, 491, 497, 566, 569, 571, 574, 701)


def load_imagenette_labels(asset_path: Path, probe_asset_path: Path | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, Path | None]:
    """Load Imagenette-500 RGB + local/ImageNet-1K labels without guessing class mappings.

    Historical `imagenette500_swap_u8.pt` stores `raw_u8` and `labels_local`, while the
    paired `imagenette500_probe.pt` in the same eval directory stores ground-truth `y_local`
    and `y_in1k`. Verify exact elementwise alignment (`y_local == labels_local`) before use.
    """
    asset = torch.load(asset_path, map_location="cpu", weights_only=False)
    u8 = asset["raw_u8"]
    yl = asset["labels_local"].long()
    yi = asset.get("labels_in1k", asset.get("y_in1k"))
    used_probe: Path | None = None
    if yi is None:
        cand = probe_asset_path if probe_asset_path is not None else asset_path.with_name("imagenette500_probe.pt")
        assert cand.is_file(), (
            f"{asset_path} lacks labels_in1k/y_in1k and sibling probe asset {cand} is missing; "
            "provide --probe-asset pointing to imagenette500_probe.pt (do not guess class mapping)."
        )
        probe = torch.load(cand, map_location="cpu", weights_only=False)
        assert "y_in1k" in probe and "y_local" in probe, f"Missing y_in1k/y_local in {cand}"
        assert torch.equal(probe["y_local"].long(), yl), (
            f"Label order mismatch between {asset_path} (labels_local) and {cand} (y_local)!"
        )
        yi = probe["y_in1k"].long()
        uniq = tuple(sorted(int(v) for v in yi.unique().tolist()))
        assert uniq == IMAGENETTE_IN1K_CLASSES, f"Unexpected Imagenette IN1K classes: {uniq}"
        used_probe = cand
    yi = yi.long()
    assert len(u8) == 500 and len(yl.unique()) == 10 and len(yi) == 500
    return u8, yl, yi, asset.get("z0"), used_probe


def geometry(x, y, ref):
    x = x.double()
    xc = x - x.mean(0)
    eig = torch.linalg.svdvals(xc).square() / max(len(x), 1)
    p = eig / eig.sum().clamp_min(1e-30)
    wc_parts = []
    for cls_id in torch.unique(y):
        mask = y == cls_id
        xc_c = x[mask]
        wc_parts.append(xc_c - xc_c.mean(0, keepdim=True))
    wc = torch.cat(wc_parts, dim=0)
    return dict(
        rms=float(x.square().mean().sqrt()),
        centered_variance=float(xc.square().mean()),
        within_class_variance=float(wc.square().mean()),
        within_class_fraction=float(wc.square().mean() / xc.square().mean().clamp_min(1e-30)),
        between_class_variance=float(xc.square().mean() - wc.square().mean()),  # P3.1
        mean_energy_fraction=float(x.mean(0).square().sum() / x.square().sum(1).mean().clamp_min(1e-30)),  # P3.1
        erank_pr=float(1 / p.square().sum().clamp_min(1e-30)),
        erank_entropy=float(torch.exp(-(p * p.clamp_min(1e-30).log()).sum())),
        cos_frozen=float(F.cosine_similarity(x, ref.double()).mean()),
        eigenvalues=eig.tolist(),
        variance_fraction={str(k): float(p[:k].sum()) for k in [1, 8, 16, 32, 64]},
        directional_snr={str(t): ((1 - t) ** 2 / t**2 * eig[:64]).tolist() for t in d.SIGMAS},
    )


def clean(v):
    return {k: x for k, x in v.items() if not k.startswith("_")}


def probes(x, ref, y, targets, folds):
    out = {}
    for norm in ("zscore", "l2"):
        rr = {}
        for name, target in targets.items():
            for wc in ("none", "both_xy"):
                a = d.nested_cv_ridge(x, target, folds, norm, y, wc)
                b = d.nested_cv_ridge(ref, target, folds, norm, y, wc)
                rr[name + "_" + wc] = {
                    "adaptive": clean(a),
                    "frozen": clean(b),
                    "paired_ci": d.paired_bootstrap_r2_diff(a["_pred_oof"], a["_tgt_oof"], b["_pred_oof"], b["_tgt_oof"]),
                }
        a = d.nested_cv_class_probe(x, y, folds, norm)
        b = d.nested_cv_class_probe(ref, y, folds, norm)
        rr["class"] = {
            "adaptive": clean(a),
            "frozen": clean(b),
            "paired_ci": d.paired_bootstrap_acc_diff(a["_correct_oof"], b["_correct_oof"]),
        }
        out[norm] = rr
    return out


@torch.inference_mode()
def main(a):
    t_diag0 = time.time()
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    dev = torch.device("cuda")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    assert ck["steps"] == a.step, f"Checkpoint step mismatch: {ck['steps']} != {a.step}"
    cfg = ck["cfg"]
    full = bool(cfg.get("full_dino", False))
    n = int(cfg.get("num_unfrozen", 4))
    split = 12 - n
    assert not full, "P3.3 runs adapt the last four blocks"
    enc = pc.EncoderStack.from_ckpt(ck, "cuda")
    tail, frozen_tail = enc.vreg_tail, enc.repa_tail

    def encode(rgb):
        r, f, sig = [], [], []
        for u in rgb.split(64):
            h = enc.h7(u)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                f.append(frozen_tail(h)[0].float().cpu())
                mu, ls, _ = tail(h)
                r.append(mu.float().cpu())
                sig.append(ls.float().exp().cpu())
        return torch.cat(r), torch.cat(f), torch.cat(sig)

    probe_p = Path(a.probe_asset) if a.probe_asset else None
    u8, yl, yi, z_in_asset, used_probe = load_imagenette_labels(Path(a.asset), probe_p)
    targets = d.compute_targets(u8.float() / 255)
    folds = d.make_stratified_folds(yl.numpy())
    r, ref, sigma = encode(u8)
    result = {
        "step": a.step,
        "mode": ck.get("mode"),
        "checkpoint_sha256": sha256(a.checkpoint),
        "asset_sha256": sha256(a.asset),
        "probe_asset_sha256": sha256(used_probe) if used_probe is not None else None,
        "scope": "full_encoder" if full else f"last_{n}",
        "sem_encoder": enc.sem, "sem_scale": enc.sem_scale, "repa_teacher": cfg.get("repa_teacher", enc.sem),
        "geometry": geometry(r, yl, ref),
        "frozen_geometry": geometry(ref, yl, ref),
        "notes": {
            "probe_protocol": "Historical nested ridge: outer test untouched; inner CV reuses outer-train normalization/PCA and class means. CIs resample images, not training seeds.",
            "forced_rollout": "Not free generation; null is Gaussian intervention, not separately trained image-only baseline.",
            "joint_metrics": "Encoder-space metrics depend on geometry; independent classifier is 10-way ridge on frozen DINO features, not 1000-way accuracy.",
        },
    }
    variational = ck.get("mode") in ("vreg", "vreg_full", "vreg_sg", "vreg_io", "vreg_imgonly")
    xi = torch.randn(r.shape, generator=torch.Generator().manual_seed(93003))
    if variational:
        result["posterior"] = {
            "mean": float(sigma.mean()),
            "min": float(sigma.min()),
            "max": float(sigma.max()),
            "image_cv": float(sigma.mean(1).std() / sigma.mean().clamp_min(1e-12)),
            "channel_cv": float(sigma.mean(0).std() / sigma.mean().clamp_min(1e-12)),
            "sampled_geometry": geometry(r + sigma * xi, yl, ref),
            "clamp_upper_fraction": float((sigma >= 0.9999).float().mean()),
            "clamp_lower_fraction": float((sigma <= 0.0025).float().mean()),
        }
    # P3.1: VAE-latent recoverability target (4x4 avg-pooled SD-VAE posterior mean, 4x8x8 = 256 dims)
    if z_in_asset is not None:
        targets["vae_latent"] = torch.nn.functional.avg_pool2d(z_in_asset.float(), 4).flatten(1).double()
    targets["appearance"] = torch.cat([targets["color"], targets["texture"]], dim=1)  # P3.1: appearance = color + texture
    # P3.1: per-layer parameter drift of the adaptive tail relative to the frozen DINOv2 weights
    drift = {}
    sd_t = tail.state_dict()
    groups = {f"block{split + i:02d}": b_ for i, b_ in enumerate(frozen_tail.blocks)}
    groups["norm"] = frozen_tail.norm
    if frozen_tail.attn_pool is not None:
        groups["attn_pool"] = frozen_tail.attn_pool
    for g_name, mod in groups.items():
        pre = f"blocks.{int(g_name[5:]) - split}." if g_name.startswith("block") else g_name + "."
        fb = {k: v.float() for k, v in mod.state_dict().items()}
        num = sum(float((sd_t[pre + k].float() - v).square().sum()) for k, v in fb.items())
        drift[g_name] = (num / max(sum(float(v.square().sum()) for v in fb.values()), 1e-30)) ** 0.5
        if g_name == "attn_pool":  # which part of the pooling head moved: the query, the key/value map or the output MLP
            for k, v in fb.items():
                if k in ("latent", "q.weight", "kv.weight", "proj.weight", "mlp.fc1.weight", "mlp.fc2.weight"):
                    drift[f"attn_pool.{k}"] = float((sd_t[pre + k].float() - v).norm() / v.norm().clamp_min(1e-30))
    drift["mu_delta_weight_fro"] = float(sd_t["mu_delta.weight"].float().norm())
    result["param_drift_rel"] = drift
    if not a.smoke:
        result["probes"] = probes(r, ref, yl, targets, folds)
        result["pca"] = d.run_pca_subspace_probes(r, targets, yl, folds)
        result["pca_frozen"] = d.run_pca_subspace_probes(ref, targets, yl, folds)

    vae = AutoencoderKL.from_pretrained(SD_VAE_DEC_REPO, revision=SD_VAE_DEC_REV, use_safetensors=True).to(dev).eval().requires_grad_(False)
    z = z_in_asset
    if z is None:
        zz = []
        for u in u8.split(32):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                zz.append((vae.encode(u.to(dev).float() / 127.5 - 1).latent_dist.mean.float() * SD_VAE_SCALE).cpu())
        z = torch.cat(zz)
    z = z.float()
    ez = torch.randn(z.shape, generator=torch.Generator().manual_seed(91001))
    ec = torch.randn(r.shape, generator=torch.Generator().manual_seed(92002))
    same = torch.arange(len(yl))
    diff = same.clone()
    classes = [torch.where(yl == i)[0] for i in range(10)]
    for i, ix in enumerate(classes):
        same[ix] = ix.roll(1)
        diff[ix] = classes[(i + 1) % 10]

    # Balanced generated labels, matched seeds across arms. Reference classifier trained on real Imagenette only.
    nr = 16 if a.smoke else 128
    sel = torch.randperm(len(yl), generator=torch.Generator().manual_seed(1234))[:nr]
    gl = yl[sel]
    Y = F.one_hot(yl, 10).double()
    fm = ref.double().mean(0)
    fs = ref.double().std(0).clamp_min(1e-6)
    RX = (ref.double() - fm) / fs
    result["denoisers"] = {}
    net = build_model(a.repa_dir, size=infer_sit_size(strip_sd_keys(ck["ema"])))  # P3.2: B or XL from weights
    keys_eval = ("ema",) if a.smoke else ("model", "ema")
    nfe_eval = (5,) if a.smoke else (25, 50)
    rollout_steps = 5 if a.smoke else 25
    for key in keys_eval:
        net.load_state_dict(strip_sd_keys(ck[key]), strict=True)
        metrics = d.eval_part_c_and_d_for_net(net, z, yi, r, ez, ec, same, diff, dev, rollout_n=nr, rollout_steps=rollout_steps)
        if variational:
            metrics["sampled_endpoint_c_and_d"] = d.eval_part_c_and_d_for_net(
                net, z, yi, r + sigma * xi, ez, ec, same, diff, dev, rollout_n=nr, rollout_steps=rollout_steps
            )
        metrics["joint_consistency"] = {}
        for nfe in nfe_eval:
            cs, rgb = [], []
            ts = torch.linspace(1, 0, nfe + 1, dtype=torch.float64)
            for ids in sel.split(32):
                x = ez[ids].to(dev, dtype=torch.float64)
                c = ec[ids].to(dev, dtype=torch.float64)
                yy = yi[ids].to(dev)
                for t, tn in zip(ts[:-1], ts[1:]):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        v, u, _ = net(x.float(), torch.full((len(ids),), float(t), device=dev), yy, cls_token=c.float(), return_proj=False)
                    x = x + (tn - t) * v.double()
                    c = c + (tn - t) * u.double()
                with torch.autocast("cuda", dtype=torch.float16):
                    im = ((vae.decode(x.float() / SD_VAE_SCALE).sample.float() + 1) / 2).clamp(0, 1)
                assert torch.isfinite(im).all() and torch.isfinite(c).all()
                rgb.append((im * 255).to(torch.uint8).cpu())
                cs.append(c.float().cpu())
            rgb = torch.cat(rgb)
            c = torch.cat(cs)
            rec, fr, rec_sigma = encode(rgb)
            sim = F.normalize(c) @ F.normalize(rec).T
            eye = torch.eye(nr, dtype=torch.bool)
            same_mask = (gl[:, None] == gl[None, :]) & ~eye
            diff_mask = gl[:, None] != gl[None, :]
            cent = r.mean(0)
            csim = F.cosine_similarity(c - cent, rec - cent).mean()
            scores = d._ridge_fit_pred(RX, Y, (fr.double() - fm) / fs, 10.0)
            order = sim.argsort(descending=True)
            rank = (order == torch.arange(nr)[:, None]).nonzero()[:, 1] + 1
            sc = sim[same_mask].mean() if same_mask.any() else torch.tensor(0.0)
            mc = sim.diag().mean()
            dm = sim[diff_mask].mean() if diff_mask.any() else torch.tensor(0.0)
            metrics["joint_consistency"][str(nfe)] = dict(
                n=nr,
                matched_cos=float(mc),
                same_class_cos=float(sc),
                diff_class_cos=float(dm),
                inst_gap=float(mc - sc),
                centered_cos=float(csim),
                relative_mse=float((c - rec).square().mean() / rec.square().mean().clamp_min(1e-12)),
                retrieval_top1=float((rank == 1).float().mean()),
                retrieval_top5=float((rank <= 5).float().mean()),
                mean_rank=float(rank.float().mean()),
                image_class_accuracy_10way=float((scores.argmax(1) == gl).float().mean()),
                generated_geometry=geometry(c, gl, rec),
            )
            if variational:
                sr = rec + rec_sigma * torch.randn(rec.shape, generator=torch.Generator().manual_seed(93004))
                metrics["joint_consistency"][str(nfe)]["sampled_reference_cos"] = float(F.cosine_similarity(c, sr).mean())
                metrics["joint_consistency"][str(nfe)]["sampled_reference_relative_mse"] = float(
                    (c - sr).square().mean() / sr.square().mean().clamp_min(1e-12)
                )
                metrics["joint_consistency"][str(nfe)]["posterior_standardized_residual_mse"] = float(
                    ((c - rec) / rec_sigma.clamp_min(1e-6)).square().mean()
                )
            # Joint image attributes: fit a semantic-to-attribute map only on real images, evaluate on generated pairs.
            at = d.compute_targets(rgb.float() / 255)
            at["appearance"] = torch.cat([at["color"], at["texture"]], dim=1)
            attrs = {}
            for name, v in targets.items():
                if name not in at:  # vae_latent has no pixel-space counterpart for generated images
                    continue
                mx = r.double().mean(0)
                sx = r.double().std(0).clamp_min(1e-6)
                pred = d._ridge_fit_pred((r.double() - mx) / sx, v, (c.double() - mx) / sx, 10.0)
                attrs[name] = {"r2": d._r2_score(pred, at[name]), "mse": float((pred - at[name]).square().mean())}
            metrics["joint_consistency"][str(nfe)]["attribute_consistency"] = attrs
        result["denoisers"][key] = metrics

    result["diag_wall_seconds"] = round(time.time() - t_diag0, 2)
    fname = f"diag_smoke_{a.step:07d}.json" if a.smoke else f"diag_{a.step:07d}.json"
    p = out / fname
    p.write_text(json.dumps(result, indent=2, allow_nan=False))
    if a.smoke:
        print(f"[DIAG SMOKE PASS] mode={ck.get('mode')} scope={result['scope']} step={a.step} wall={result['diag_wall_seconds']}s -> {p}", flush=True)
        return
    if not a.no_publish:
        publish(p, a.repo, a.run, a.step, "diagnostics", result, a.entity, a.project, a.group)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("checkpoint", "run", "repa-dir", "asset", "out", "repo", "entity", "project", "group"):
        p.add_argument("--" + k, required=True)
    p.add_argument("--probe-asset", default="", help="Optional path to imagenette500_probe.pt (defaults to sibling of --asset)")
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--no-publish", action="store_true", help="P3.1: write JSON locally only")
    main(p.parse_args())
