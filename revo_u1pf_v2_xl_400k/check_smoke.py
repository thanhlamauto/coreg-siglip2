"""Check of the 60 smoke steps: DINO trained 11-30, frozen from 30, ramps 30-40, restart at 30, one lambda check at 20.
check_smoke.py DIR | DIR vram | DIR time LATENCY_JSON N_GPUS"""
import csv, json, math, sys
from pathlib import Path
d = Path(sys.argv[1]); R = {int(r["step"]): r for r in csv.DictReader(open(d / "train_log.csv"))}; f = lambda s, k: float(R[s][k])
if sys.argv[2:3] == ["vram"]: print(max(f(s, "vram_gb") for s in R)); sys.exit()
if sys.argv[2:3] == ["time"]:
    from eval_xl import REAL
    v = sorted(f(s, "it_per_sec") for s in range(46, 60))[7]; ms = json.load(open(sys.argv[3]))["sit_euler10_bs64_compiled"] / 640; n = int(sys.argv[4])
    nfe = lambda c: c[1][1] + (182 if c[3] != "none" else 0); h = {s: sum(c[2] * nfe(c) for c in C) * ms / 3.6e6 / n * 1.1 for s, C in REAL.items()}
    print(f"{v:.2f} it/s: training about {4e5 / v / 3600:.0f} h; evaluation about {sum(h.values()) - h[400000]:.1f} h before 400K and {h[400000]:.1f} h at 400K"); sys.exit()
assert sorted(R) == list(range(1, 61)), sorted(R)   # row s is the update made at step s - 1
assert all(math.isfinite(float(v)) for r in R.values() for v in r.values())
assert all(f(s, "grad_norm_dino") == 0 for s in [*range(1, 11), *range(31, 61)]) and all(f(s, "grad_norm_dino") > 0 for s in range(11, 31)), "DINO phases"
assert f(30, "cos_to_orig_dino") < 1 and f(10, "cos_to_orig_dino") > 0.99999
assert f(30, "cls_scale") == 1 and f(41, "cls_scale") == f(60, "cls_scale") == 0, "clean ramp"
C = ("0000030.pt", "0000060.pt")
import torch
A, B = (torch.load(d / "checkpoints" / c, map_location="cpu", weights_only=False, mmap=True) for c in C); m = A["lam_mult"]
q = json.loads((d / "lam_check.json").read_text()); assert A["lam_checked"] and m == B["lam_mult"] == q["lam_mult"] and (m == 1.0) == (0.05 <= q["grad_ratio"] <= 1.20), "lam_mult"
near = lambda a, b: abs(a - b) < 2e-5
assert near(f(1, "lam_prior"), 0.005) and near(f(20, "lam_prior"), 0.05) and near(f(30, "lam_prior"), 0.05 * m) and near(f(36, "lam_prior"), 0.125 * m) and near(f(60, "lam_prior"), 0.20 * m), "lambda ramp"
assert f(31, "pf_prob") == 0 and f(36, "pf_prob") == 0.25 and f(60, "pf_prob") == 0.5 and sum(f(s, "pf_taken") for s in range(41, 61)) / 20 > 0.3, "prior forcing"
assert 0.05 < sum(f(s, "drop_joint") for s in R) / 60 < 0.15, "joint dropout rate"
assert all(abs(f(s, "norm_rms") - f(s, "ref_rms")) < 2e-3 for s in R), "CLS is not on the reference RMS"
D = [json.loads(l) for l in open(d / "diag.jsonl")]; assert {r["step"] for r in D} >= {30, 60} and all(math.isfinite(x) for v in D[-1].values() for x in (v.values() if isinstance(v, dict) else [v]))
s = json.loads((d / "dino_freeze_checksum.json").read_text()); assert s["step"] == 30 and s["sha256"] == A["vreg_sha"] == B["vreg_sha"] and A["dino_frozen"]
assert all(torch.equal(v, B["vreg_tail"][k]) for k, v in A["vreg_tail"].items()), "DINO weights changed after the freeze"
assert len(A["opt"]["param_groups"]) == len(B["opt"]["param_groups"]) == 1, "DINO is still in the optimizer"
assert any(not torch.equal(v, B["prior"][k]) for k, v in A["prior"].items()) and B["ema"]["null_cls_emb"].any()
assert not A["model"]["final_linear_cls.weight"].any() and (d / "samples/step_0000060.png").is_file()
print("SMOKE_LOG_OK: schedule, freeze, restart, lambda check, joint dropout, RMS, diagnostics and preview are right")
