"""Training and evaluation progress for `run_xl_400k.sh status`."""
import csv, json, os
from pathlib import Path

W, O = Path(os.environ["WORK"]), Path(os.environ["OUT"])
if (W / "train_log.csv").is_file():
    R = list(csv.DictReader(open(W / "train_log.csv")))[-20:]
    if R:
        r = R[-1]; s = int(r["step"]); v = sorted(float(q["it_per_sec"]) for q in R)[len(R) // 2]
        print(f"step {s:,} / 400,000   {v:.2f} it/s   about {(400_000 - s) / max(v, 1e-9) / 3600:.1f} h of training left (without evaluation)   VRAM {r['vram_gb']} GB\n  " + "  ".join(f"{k}={r[k]}" for k in ("loss_img", "loss_repa", "loss_prior", "lam_prior", "lam_mult", "cls_scale", "pf_prob", "lr_dino")))
m = lambda v: v["mean"] if isinstance(v, dict) else v
if (W / "diag.jsonl").is_file():
    for d in map(json.loads, open(W / "diag.jsonl").readlines()[-3:]): print("  diag", {k: m(d.get(k)) for k in ("step", "grad_ratio", "val_img_clean_ema", "val_img_noisy_ema", "val_img_null_ema", "val_prior_ema", "cos_to_orig_dino", "dino_erank")})
if (O / "fid.csv").is_file():
    for r in list(csv.DictReader(open(O / "fid.csv")))[-5:]: print(f"  FID step {r['step']} {r['cell']}: {float(r['fid']):.2f}  recall {float(r['recall']):.3f}")
