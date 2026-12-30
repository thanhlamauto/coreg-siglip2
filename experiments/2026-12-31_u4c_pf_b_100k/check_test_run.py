"""Log check of `run.sh test`: 60 steps, DINO trained 11-30, frozen from step 30, ramps 30-40, restart at 30."""
import csv, json, math, sys
from pathlib import Path
d = Path(sys.argv[1]); R = {int(r["step"]): r for r in csv.DictReader(open(d / "train_log.csv"))}; f = lambda s, k: float(R[s][k])
assert sorted(R) == list(range(1, 61)), sorted(R)   # row s is the update made at step s - 1
assert all(math.isfinite(float(v)) for r in R.values() for v in r.values())
assert all(f(s, "grad_norm_dino") == 0 for s in [*range(1, 11), *range(31, 61)]), "DINO got a gradient while frozen"
assert f(30, "cos_frozen") < 1, "DINO did not move while it was trained"
assert f(30, "cls_scale") == 1 and f(41, "cls_scale") == f(60, "cls_scale") == 0, "clean ramp"
assert abs(f(1, "lam_prior") - 0.005) < 1e-6 and f(30, "lam_prior") == 0.05 and abs(f(36, "lam_prior") - 0.125) < 1e-6 and f(60, "lam_prior") == 0.20, "lambda ramp"
assert f(31, "pf_prob") == 0 and f(36, "pf_prob") == 0.25 and f(60, "pf_prob") == 0.5, "prior-forcing ramp"
assert all(abs(f(s, "norm_rms") - f(s, "ref_rms")) < 2e-3 for s in R), "CLS is not on the reference RMS"
D = [json.loads(l) for l in open(d / "diag.jsonl")]; assert {r["step"] for r in D} >= {30, 60}
for k in ("val_loss_prior", "val_loss_prior_raw", "val_vloss_img_clean_raw", "val_vloss_img_noisy_raw", "grad_norm_ratio_prior_over_img", "grad_ratio_eff", "cos_to_frozen_mean", "mu_effective_rank", "raw_global_rms", "pca_var_explained", "pca_scale", "z_erank_flat", "z_erank_quad", "inter_quad_cos", "val_img_clean_ema", "val_img_noisy_ema", "val_img_null_ema", "val_prior_ema"):
    assert math.isfinite(D[-1][k]), k
assert (d / "dino_freeze_checksum.json").is_file() and all((d / "checkpoints" / f"00000{s}.pt").is_file() for s in (30, 60))
import torch
A, B = (torch.load(d / "checkpoints" / f"00000{s}.pt", map_location="cpu", weights_only=False, mmap=True) for s in (30, 60))
assert all(torch.equal(v, B["vreg_tail"][k]) for k, v in A["vreg_tail"].items()), "DINO weights changed after the freeze"
P = torch.load(d.parent / "pca_2x2_192.pt", weights_only=True); assert all(torch.equal(P[k], A["pca_2x2_192"][k]) and torch.equal(P[k], B["pca_2x2_192"][k]) for k in P), "the PCA changed after the restart"
assert A["model"]["spatial_proj.weight"].abs().sum() > 0, "spatial_proj did not train"
assert any(not torch.equal(v, B["prior"][k]) for k, v in A["prior"].items())
print("TEST_LOG_OK: schedule, freeze, restart, RMS and diagnostics are right")
