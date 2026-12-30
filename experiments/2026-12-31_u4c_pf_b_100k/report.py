"""Write REPORT.md from fid.csv, diag.jsonl, val_t.jsonl and latency.jsonl, next to the reference runs at 100K."""
import csv, json, os
from pathlib import Path
import jobs
OUT = Path(os.environ["OUT"]); O = OUT / jobs.NAME; D = Path(os.environ["WORK"]) / jobs.NAME
# FID-10K at 100K with the same reference and seeds, given by the experiment owner. A cell that is not listed is shown as "-". (z file, solver) -> FID
REF = {"U1-PF v2 (1 x 768)": {("w1", "euler-10"): 29.26, ("w1p75", "euler-10"): 12.11, ("w1p75", "sde-250"): 10.73}, "U4-PF (4 x 768)": {}}
CLS = lambda c: "real z (Oracle)" if c == "real" else f"prior w={c[1:].replace('e50', '').replace('p', '.')}, {'Euler-50' if c.endswith('e50') else 'Heun-20'}"
L = ["# U4C-PF, SiT-B/2, 2x2 semantic tokens (4 x 192)", "", "The image model gets clean tokens at every step (alpha = inf). `w` is guidance of the token prior: it costs no extra SiT image evaluation, but only `w=1` is unguided. One seed.", ""]
R = [r for r in csv.DictReader(open(O / "fid.csv")) if r.get("status", "ok") == "ok"] if (O / "fid.csv").is_file() else []
H = ["| tokens | solver | n | FID | sFID | IS | Precision | Recall |", "|---|---|---:|---:|---:|---:|---:|---:|"]
key = lambda r: (r["solver"] == "sde", int(r["nfe"]) != 10, r["tag"].split("|")[1] != "real", r["tag"].split("|")[1])
for s in sorted({int(r["step"]) for r in R}):
    ref = s == 100_000; L += [f"## Step {s}", "", H[0] + "".join(f" {k}, FID |" for k in REF) * ref, H[1] + "---:|" * len(REF) * ref]
    for r in sorted((r for r in R if int(r["step"]) == s), key=key):
        c, sv = r["tag"].split("|")[1], f"{r['solver']}-{r['nfe']}"; x = "".join(f" {REF[k].get((c, sv), '-')} |" for k in REF) if ref else ""
        L.append(f"| {CLS(c)} | {sv} | {r['n']} | " + " | ".join(f"{float(r[k]):.{q}f}" for k, q in (("fid", 2), ("sfid", 2), ("is", 1), ("precision", 3), ("recall", 3))) + " |" + x)
    L.append("")
if (D / "diag.jsonl").is_file():
    K = ("val_img_clean_ema", "val_img_noisy_ema", "val_img_null_ema", "val_prior_ema", "grad_ratio_eff", "z_erank_flat", "z_erank_quad", "inter_quad_cos", "cos_to_frozen_mean"); G = {r["step"]: r for r in map(json.loads, open(D / "diag.jsonl"))}; r = next(iter(G.values()))
    L += ["## Signals on 2,048 fixed validation images", "", f"PCA 768 -> 192: {r['pca_var_explained']:.1%} of the variance kept, scale {r['pca_scale']:.4f}.", "", "| step | " + " | ".join(K) + " |", "|---:|" + "---:|" * len(K)] + [f"| {s} | " + " | ".join(f"{q[k]:.4g}" for k in K) + " |" for s, q in sorted(G.items())] + [""]
for n, t in (("val_t.jsonl", "Image velocity loss by t, real clean tokens and pure-noise tokens"), ("latency.jsonl", "Latency, one idle GPU, no VAE")):
    if (O / n).is_file(): L += [f"## {t}", "```", (O / n).read_text().strip(), "```", ""]
(OUT / "REPORT.md").write_text("\n".join(L)); print("\n".join(L))
