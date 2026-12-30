#!/usr/bin/env python3
"""Evaluation of one checkpoint (EMA weights). The image pass always gets a clean CLS from its first step (alpha = inf).

    eval_xl.py cls CKPT DIR STEP          CLS files of every cell of STEP: real validation CLS and prior samples
    eval_xl.py worker CKPT DIR STEP GPU   file-locked scorer, one process per GPU; finished cells are skipped
    eval_xl.py latency CKPT OUT_JSON      idle GPU, without the VAE
    eval_xl.py adm-check DIR              score one small sample set with the TensorFlow and the PyTorch ADM scorer
    eval_xl.py report                     $OUT/REPORT.md and $OUT/SUMMARY_u1pf_v2_xl_400k.md
Noise seeds, solvers and the ADM scorers are those of experiments/2026-12-25_1stage_online_prior_100k/eval_unified.py.
"""
import csv, fcntl, json, math, os, re, subprocess, sys, time
from pathlib import Path

import numpy as np
import torch

from models_fast import (CLS_NOISE_SEED, NOISE_SEED, SD_VAE_DEC_REPO, SD_VAE_DEC_REV, SD_VAE_SCALE, apply_reference_rms_constraint, build_dino_stack,
                         build_fast_reg_sit, infer_sit_size, preprocess_u8_to_dino224, strip_sd_keys)
from p211_samplers import euler_guided_sample, make_guided_vel_fn, sde250_guided_async
from unified import NULL, load_unified_prior, sample_cls

HERE, INF, TEST = Path(__file__).resolve().parent, float("inf"), os.environ.get("XL_TEST") == "1"
OUT = Path(os.environ.get("OUT", ".")); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
E5, E10, E50, SDE = ("euler", 5), ("euler", 10), ("euler", 50), ("sde", 250); K10, K50 = 10_000, 50_000
T = (0.05, 0.75)   # interval of Joint-CFG
# (CLS, solver, n, guidance, scale). CLS: "real", or "w<scale>" for the prior with Heun-20, "w<scale>h10" for Heun-10.
MID = [(c, E10, K10, "none", 1.0) for c in ("real", "w1", "w1.5", "w1.6", "w1.75")]
J1, J2 = ("w1.35", SDE, "joint_cfg", 1.5), ("w1.5", SDE, "joint_cfg", 1.75)
CELLS = {
    50_000: MID, 100_000: MID, 200_000: MID + [(c, SDE, K10, "none", 1.0) for c in ("w1", "w1.6")], 300_000: MID,
    400_000: [("real", E10, K10, "none", 1.0), ("real", SDE, K10, "none", 1.0), ("w1.75", E5, K50, "none", 1.0), ("w1.6", E10, K50, "none", 1.0), ("w1.75", E10, K50, "none", 1.0), ("w1.6h10", E10, K50, "none", 1.0), ("w1.6", E50, K50, "none", 1.0)]
    + [(c, SDE, K10, "none", 1.0) for c in ("w1.35", "w1.5", "w1.6", "w1.75")] + [(c, v, K10, g, w) for c, v, g, w in (J1, J2)] + [("w1", SDE, K50, "none", 1.0)],
}
# After the FID-10K sweep, the best prior scale and the best Joint-CFG setting are scored again with 50K images (second pass).
SWEEP = {400_000: (K50, [[c for c in CELLS[400_000] if c[1] == SDE and c[2] == K10 and c[0] != "real" and (c[3] != "none") == joint] for joint in (False, True)])}
REAL = {**CELLS, 400_000: CELLS[400_000] + [("w1.6", SDE, K50, "none", 1.0), ("w1.5", SDE, K50, "joint_cfg", 1.75)]}   # for the time estimate
if TEST:
    S6 = ("sde", 6); CELLS = {60: [("real", ("euler", 2), 64, "none", 1.0), ("w1.6h10", ("euler", 2), 64, "none", 1.0), ("w1.35", S6, 64, "joint_cfg", 1.5), ("w1.5", S6, 64, "joint_cfg", 1.75), ("w1.5", S6, 64, "none", 1.0), ("w1.6", S6, 64, "none", 1.0)]}
    SWEEP = {60: (128, [CELLS[60][4:6], CELLS[60][2:4]])}
FIELDS = ["cell", "step", "n", "cls", "w_prior", "prior_solver", "prior_evals", "solver", "steps", "guidance", "cfg_scale", "cfg_tmin", "cfg_tmax", "sit_nfe", "fid", "sfid", "is", "precision", "recall", "scorer", "sampling_s"]
name = lambda c: f"{c[0]}_{c[1][0]}{c[1][1]}_n{c[2]}" + ("" if c[3] == "none" else f"_{c[3]}{c[4]}")
log = lambda *m: print(time.strftime("[%H:%M:%S]"), *m, flush=True)
amp = lambda: torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda")


def rows():
    p = OUT / "fid.csv"; return list(csv.DictReader(open(p))) if p.is_file() else []


def cells(step):
    """Fixed cells, then the winners of the FID-10K sweep once all of its rows exist."""
    out = list(CELLS[step]); n, groups = SWEEP.get(step, (0, []))
    F = {r["cell"]: float(r["fid"]) for r in rows() if int(r["step"]) == step}
    if groups and all(name(c) in F for q in groups for c in q): out += [(b[0], b[1], n, b[3], b[4]) for b in (min(q, key=lambda c: F[name(c)]) for q in groups)]
    return out


def parse_cls(c):
    w, h = re.fullmatch(r"w([\d.]+)(h10)?", c).groups(); return float(w), 10 if h else 20


def atomic(p, save):
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp"); save(tmp); os.replace(tmp, p)


def save_npz(p, **k):
    with open(p, "wb") as f: np.savez(f, **k)


def load_sit(ck):
    b = torch.load(str(ck), map_location="cpu", weights_only=False, mmap=True); sd = strip_sd_keys(b["ema"]); m = build_fast_reg_sit(os.environ["REPA_DIR"], infer_sit_size(sd)); m.load_state_dict(sd, strict=True)
    return m.to(dev).eval().requires_grad_(False), int(b["steps"])


@torch.no_grad()
def real_cls(ck, rgb):
    early, repa, vreg, dm, ds = build_dino_stack(dev); vreg.load_state_dict(torch.load(str(ck), map_location="cpu", weights_only=False, mmap=True)["vreg_tail"], strict=True); out = []
    for i in range(0, len(rgb), 128):
        with amp(): h = early(preprocess_u8_to_dino224(rgb[i:i + 128].to(dev), dm, ds)); rf, _ = repa(h); uc, _ = vreg(h)
        out.append(apply_reference_rms_constraint(uc.float(), rf.float())[0].cpu())
    return torch.cat(out)


def cmd_cls(ck, D, step):
    need = {}
    for c in cells(step): need[c[0]] = max(need.get(c[0], 0), c[2])
    D.mkdir(parents=True, exist_ok=True); need = {k: n for k, n in need.items() if not (D / f"{k}.pt").is_file() or len(torch.load(D / f"{k}.pt", weights_only=True)["c0"]) < n}
    if "real" in need:
        E = Path(os.environ["EVAL_DIR"]); p = E / "in1k_val_10k_bal.pt"; p = p if p.is_file() else E / "oracle_bal_10k.pt"; b = torch.load(p, map_location="cpu", weights_only=True); n = need.pop("real")
        assert torch.equal(b["y"][:n].long(), torch.arange(n) % 1000); atomic(D / "real.pt", lambda q: torch.save({"c0": real_cls(ck, b["rgb224_u8"][:n]), "evals": 0, "source": p.name}, q)); log("CLS real from", p.name)
    if need:
        m = load_unified_prior(ck, os.environ["REPA_DIR"], dev)
        if dev.type == "cuda": m.compile()
    for k, n in need.items():
        w, h = parse_cls(k); c, ev = sample_cls(m, torch.arange(n) % 1000, w, h, True, dev); assert torch.isfinite(c).all() and ev == (2 * h - 1) * (2 if w != 1 else 1)
        atomic(D / f"{k}.pt", lambda q: torch.save({"c0": c, "evals": ev}, q)); log("CLS", k, n, f"prior Heun-{h}, {ev} evaluations, rms {float(c.pow(2).mean().sqrt()):.4f}")


noise = lambda idx, shape, seed: torch.stack([torch.randn(shape, generator=torch.Generator().manual_seed(seed + int(i))) for i in idx]).to(dev)


@torch.no_grad()
def images(cell, vel, vae, c0, i0, i1, bs):
    """Images i0..i1 of a cell. The noise depends on the image index, and for the SDE on the batch start, never on the number of GPUs."""
    _, (sv, nfe), n, g, w = cell; out, calls = np.empty((i1 - i0, 256, 256, 3), np.uint8), 0; kw = dict(alpha=INF, guidance=g, weight=w)
    if g == "joint_cfg": kw |= dict(cfg_tmin=T[0], cfg_tmax=T[1])
    for s in range(i0, i1, bs):
        idx = np.arange(s, min(s + bs, i1)); x, e, y = noise(idx, (4, 32, 32), NOISE_SEED), noise(idx, (768,), CLS_NOISE_SEED), torch.from_numpy(idx % 1000).to(dev); kw["c0_override"] = c0[idx].to(dev)
        z, _, calls = euler_guided_sample(vel, x, e, y, nfe, **kw) if sv == "euler" else sde250_guided_async(vel, x, e, y, 3_456_789 + s, steps=nfe, **kw)
        for b in range(0, len(z), 50):
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"): im = vae.decode((z[b:b + 50].float() / SD_VAE_SCALE).to(memory_format=torch.channels_last)).sample
            out[s - i0 + b:s - i0 + b + len(im)] = ((im.float() + 1) * 127.5).clamp(0, 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    return out, calls


RX = {"is": r"Inception Score:\s*([-+0-9.eE]+)", "fid": r"(?<!s)FID:\s*([-+0-9.eE]+)", "sfid": r"sFID:\s*([-+0-9.eE]+)", "precision": r"Precision:\s*([-+0-9.eE]+)", "recall": r"Recall:\s*([-+0-9.eE]+)"}


def adm(files, backend):
    """files: npz shards. tf = the original ADM evaluator, torch = the same Inception graph in PyTorch."""
    A = Path(os.environ["ADM_DIR"]).resolve(); ref, env = str(A / "VIRTUAL_imagenet256_labeled.npz"), dict(os.environ); one = None; cache = os.environ["ADM_CACHE_DIR"]
    if backend == "torch": cmd = [sys.executable, str(HERE / "adm_torch.py"), "--model", str(A / "inception-2015-12-05.pt"), "--ref", ref, "--samples", *map(str, files), "--ref-cache", f"{cache}/ref_pool_torch.npy", "--adm-print"]
    else:
        env["LD_LIBRARY_PATH"] = env.get("ADM_LD_LIBRARY_PATH", ""); one = files[0].with_name(f"merged_{os.getpid()}_{files[0].name}"); np.savez(one, arr_0=np.concatenate([np.load(f)["arr_0"] for f in files]))
        cmd = [env["ADM_PYTHON"], str(HERE / "adm_cached.py"), str(Path(env["GD_DIR"]) / "evaluations/evaluator.py"), ref, str(one), cache]
    p = subprocess.run(cmd, cwd=A, capture_output=True, text=True, env=env); o = p.stdout + "\n" + p.stderr
    if one: one.unlink()
    if p.returncode: raise RuntimeError(f"ADM {backend} rc={p.returncode}: {o[-1500:]}")
    r = {k: float(re.findall(x, o)[-1]) for k, x in RX.items()}; assert all(map(math.isfinite, r.values())), r; return r


def add_row(p, row):
    with open(p.with_suffix(".lock"), "a+") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX); new = not p.is_file()
        with open(p, "a", newline="") as f:
            w = csv.DictWriter(f, FIELDS); w.writeheader() if new else None; w.writerow(row)


def cmd_worker(ck, D, step, gpu, N):
    """Every GPU makes its share of each cell; whoever is free first scores a cell whose shares are complete."""
    J = D / "jobs"; J.mkdir(parents=True, exist_ok=True); csv_p = OUT / "fid.csv"; bs = 8 if TEST else 250; ok = lambda j: (J / f"{j}.done").is_file(); bad = lambda j: (J / f"{j}.fail").is_file()
    done = {(r["cell"], int(r["step"])) for r in rows()}; jobs = []
    for c in cells(step):
        if (name(c), step) not in done: jobs += [(f"{name(c)}_s{k}of{N}", c, k, []) for k in range(N)] + [(f"{name(c)}_score", c, None, [f"{name(c)}_s{k}of{N}" for k in range(N)])]
    net = vel = vae = None; failed = 0; shard = lambda c, k: D / f"{name(c)}_s{k}of{N}.npz"
    while todo := [j for j in jobs if not ok(j[0]) and not bad(j[0])]:
        worked = False
        for jid, c, k, deps in todo:
            if ok(jid) or bad(jid): continue
            if any(map(bad, deps)): (J / f"{jid}.fail").write_text("a share failed\n"); failed += 1; continue
            if not all(map(ok, deps)): continue
            try: os.close(os.open(J / f"{jid}.lock", os.O_CREAT | os.O_EXCL))
            except FileExistsError: continue
            if ok(jid): (J / f"{jid}.lock").unlink(); continue
            worked, t0 = True, time.time()
            try:
                if k is not None:
                    if vel is None:
                        from diffusers import AutoencoderKL
                        net, _ = load_sit(ck); net = torch.compile(net) if dev.type == "cuda" and not TEST else net; vel = make_guided_vel_fn(net, dev, compute_v_cls=False)
                        vae = AutoencoderKL.from_pretrained(SD_VAE_DEC_REPO, revision=SD_VAE_DEC_REV, use_safetensors=True).to(dev, memory_format=torch.channels_last).eval().requires_grad_(False)
                    nb = math.ceil(c[2] / bs); i0, i1 = (min(nb * q // N * bs, c[2]) for q in (k, k + 1)); im, calls = images(c, vel, vae, torch.load(D / f"{c[0]}.pt", weights_only=True)["c0"], i0, i1, bs)
                    atomic(shard(c, k), lambda q: save_npz(q, arr_0=im, n=len(im), nfe=calls, s=time.time() - t0)); del im
                else:
                    F = [shard(c, q) for q in range(N)]; z = [np.load(f) for f in F]; assert sum(int(q["n"]) for q in z) == c[2]; torch.cuda.empty_cache() if dev.type == "cuda" else None; B = os.environ["ADM_BACKEND"]; r = adm(F, B); real = c[0] == "real"
                    add_row(csv_p, dict(cell=name(c), step=step, n=c[2], cls="real" if real else "prior", w_prior="" if real else parse_cls(c[0])[0], prior_solver="" if real else f"heun-{parse_cls(c[0])[1]}", prior_evals=torch.load(D / f"{c[0]}.pt", weights_only=True)["evals"],
                                        solver=c[1][0], steps=c[1][1], guidance=c[3], cfg_scale=c[4], cfg_tmin=T[0] if c[3] == "joint_cfg" else 0.0, cfg_tmax=T[1] if c[3] == "joint_cfg" else 1.0, sit_nfe=max(int(q["nfe"]) for q in z), scorer=B, sampling_s=round(max(float(q["s"]) for q in z), 1), **{q: round(v, 4) for q, v in r.items()}))
                    if not TEST: [f.unlink() for f in F]
                    log(f"FID step {step} {name(c)}: " + " ".join(f"{q}={v:.4f}" for q, v in r.items()))
                (J / f"{jid}.done").write_text(f"{time.time() - t0:.1f}\n"); log(f"[gpu {gpu}] {jid} {time.time() - t0:.0f} s")
            except Exception as e: (J / f"{jid}.fail").write_text(f"{type(e).__name__}: {e}\n"); failed += 1; log(f"[gpu {gpu}] FAIL {jid}: {type(e).__name__}: {str(e)[:1500]}")
            finally: (J / f"{jid}.lock").unlink(missing_ok=True)
        if not worked: time.sleep(3)
    if failed or any(bad(j[0]) for j in jobs): sys.exit(1)


@torch.no_grad()
def cmd_latency(ck, out):
    """Median of 12. bs 1 (eager and CUDA graphs) and bs 64 (compiled). The prior uses CFG with both branches in one batch."""
    R = {"gpu": torch.cuda.get_device_name() if dev.type == "cuda" else "cpu", "unit": "ms per batch"}
    for mode, B in (("eager", 1), ("reduce-overhead", 1), ("compiled", 64)):
        prior = load_unified_prior(ck, os.environ["REPA_DIR"], dev); net, _ = load_sit(ck)
        if mode != "eager" and dev.type == "cuda": k = dict(mode="reduce-overhead") if mode == "reduce-overhead" else {}; prior.compile(**k); net.compile(**k)
        y = torch.arange(B, device=dev); y2 = torch.cat([y, torch.full_like(y, NULL)]); mark = getattr(torch.compiler, "cudagraph_mark_step_begin", lambda: None)

        def cls(n):
            g = torch.linspace(1, 0, n + 1).tolist(); c = torch.randn(B, 768, device=dev)
            def V(c, t):
                mark(); p, u = prior(torch.cat([c, c]), torch.full((2 * B,), t, device=dev), y2).clone().chunk(2); return u + 1.6 * (p - u)
            for i in range(n):
                v = V(c, g[i]); v = (v + V(c + (g[i + 1] - g[i]) * v, g[i + 1])) / 2 if i < n - 1 else v; c = c + (g[i + 1] - g[i]) * v

        def img(n):
            x, c = torch.randn(B, 4, 32, 32, device=dev), torch.randn(B, 768, device=dev)
            for i in range(n): mark(); x = x - net(x, torch.full((B,), 1 - i / n, device=dev), y, c, return_proj=False, compute_v_cls=False)[0].clone() / n

        for k, f in (("prior_heun20", lambda: cls(20)), ("prior_heun10", lambda: cls(10)), ("sit_euler10", lambda: img(10)), ("sit_euler50", lambda: img(50))):
            q = []
            with amp():
                for i in range(3 if TEST else 15):
                    if dev.type == "cuda": torch.cuda.synchronize()
                    t = time.perf_counter(); f()
                    if dev.type == "cuda": torch.cuda.synchronize()
                    q.append((time.perf_counter() - t) * 1e3)
            q = sorted(q[1 if TEST else 3:]); R[f"{k}_bs{B}_{mode}"] = round(q[len(q) // 2], 2)
        del prior, net
        if dev.type == "cuda": torch.cuda.empty_cache()
    atomic(Path(out), lambda p: p.write_text(json.dumps(R, indent=1))); log(R)


def cmd_adm_check(D):
    """Prints tf only when the TensorFlow scorer works here and agrees with the PyTorch one."""
    F = sorted(D.glob("*_s0of*.npz"))[0]; F = [F.with_name(re.sub(r"_s0of", f"_s{k}of", F.name)) for k in range(int(re.search(r"of(\d+)\.npz", F.name).group(1)))]; a = adm(F, "torch"); b = adm(F, "tf"); print("torch", a); print("tf", b)
    assert abs(a["fid"] - b["fid"]) < 0.005 * b["fid"] and abs(a["sfid"] - b["sfid"]) < 0.005 * b["sfid"], "the two scorers differ"; print("TF_OK")


def cmd_report():
    R = rows(); g = lambda r: "none" if r["guidance"] == "none" else f"{'Joint-CFG' if r['guidance'] == 'joint_cfg' else 'label CFG'} {float(r['cfg_scale']):g}, t in [{r['cfg_tmin']}, {r['cfg_tmax']}]"
    H = "| step | n | solver | CLS | prior solver | image guidance | SiT NFE | FID | sFID | IS | Precision | Recall |\n|---:|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|"
    line = lambda r: f"| {r['step']} | {r['n']} | {r['solver']}-{r['steps']} | {'real' if r['cls'] == 'real' else 'prior w=' + format(float(r['w_prior']), 'g')} | {r['prior_solver'] or '-'} | {g(r)} | {r['sit_nfe']} | {float(r['fid']):.2f} | {float(r['sfid']):.2f} | {float(r['is']):.1f} | {float(r['precision']):.3f} | {float(r['recall']):.3f} |"
    R.sort(key=lambda r: (int(r["step"]), -int(r["n"]), r["solver"], int(r["steps"]), r["guidance"], r["cls"], float(r["w_prior"] or 0))); L = ["# REVO U1-PF v2, SiT-XL/2", "", "EMA weights, clean CLS from the first image step. FID-10K and FID-50K are not comparable.", "", H, *map(line, R)]
    lat = [f"| {p.stem} | {k} | {v} |" for p in sorted(OUT.glob("latency_*.json")) for k, v in json.loads(p.read_text()).items() if k != "unit"]
    if lat: L += ["", "## Latency, one idle GPU, without the VAE (ms per batch)", "", "| file | case | value |", "|---|---|---:|", *lat]
    d = Path(os.environ["WORK"]) / "diag.jsonl"; m = lambda v: v["mean"] if isinstance(v, dict) else v; K = ("val_img_clean_ema", "val_img_noisy_ema", "val_img_null_ema", "val_prior_ema", "val_prior_raw", "grad_ratio", "lam_mult", "cos_to_orig_dino", "dino_erank", "prior_gen_rms")
    if d.is_file(): L += ["", "## Validation signals", "", "| step | " + " | ".join(K) + " |", "|---:|" + "---:|" * len(K)] + [f"| {r['step']} | " + " | ".join(str(m(r[k])) for k in K) + " |" for r in map(json.loads, open(d))]
    (OUT / "REPORT.md").write_text("\n".join(L) + "\n")
    F = [r for r in R if int(r["step"]) == 400_000 and int(r["n"]) == K50]; S = ["# U1-PF v2, SiT-XL/2, 400K steps (80 epochs), FID-50K", ""]
    if F:
        u, c = [min(q, key=lambda r: float(r["fid"])) if q else None for q in ([r for r in F if r["guidance"] == "none"], [r for r in F if r["guidance"] != "none"])]
        S += [H, *map(line, F), "", "Best without image guidance: " + (f"**{float(u['fid']):.2f}** (prior w={u['w_prior']}, {u['solver']}-{u['steps']})" if u else "-"), "", "With Joint-CFG: " + (f"**{float(c['fid']):.2f}** (prior w={c['w_prior']}, {g(c)}, {c['sit_nfe']} NFE)" if c else "-")]
        S += ["", "Sweep with FID-10K. It chose the SDE-250 prior scale (among w > 1) and the Joint-CFG setting that were then scored with 50K images:", "", H, *map(line, [r for r in R if int(r["step"]) == 400_000 and int(r["n"]) == K10])]
    else: S += ["The 400K evaluation has not finished."]
    S += ["", "## Published numbers (from the papers, not measured here)", "", "| method | FID-50K | training |", "|---|---:|---|", "| DF-XL/2 | 1.93 | 80 epochs |", "| DF-XL/2 | 1.84 | 100 epochs |", "| REG-XL/2 | 1.86 | 80 epochs, with CFG |", "| RECON-XL/2 | 3.25 | 80 epochs, unguided |", "",
          "`prior w` above 1 is guidance of the CLS prior. It costs no extra SiT image evaluation, but it is guidance: only the row with w=1 and no image guidance is strictly unguided.",
          f"Scorer: {', '.join(sorted({r['scorer'] for r in R})) or '-'} (tf = original ADM evaluator, torch = the same Inception graph in PyTorch)."]
    (OUT / "SUMMARY_u1pf_v2_xl_400k.md").write_text("\n".join(S) + "\n"); print("\n".join(S if F else L))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "cls": cmd_cls(Path(a[1]), Path(a[2]), int(a[3]))
    elif a[0] == "worker": cmd_worker(Path(a[1]), Path(a[2]), int(a[3]), a[4], int(os.environ.get("EVAL_SHARDS", 1)))
    elif a[0] == "latency": cmd_latency(Path(a[1]), a[2])
    elif a[0] == "adm-check": cmd_adm_check(Path(a[1]))
    elif a[0] == "report": cmd_report()
    else: sys.exit(__doc__)
