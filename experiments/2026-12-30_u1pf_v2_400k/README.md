# REVO Pure Unified `U1-PF v2`, SiT-B/2, 0 → 400K

One network does both jobs: SiT-B/2 draws the image and, on a single CLS token, also predicts the CLS velocity (the prior). Extra cost: 1,774,848 parameters.
ImageNet 256×256, global batch 256, seed 0. Scored at 50K, 100K, 200K (FID-10K) and 400K (FID-50K).

## Run

```bash
export ROOT=/path/with/300GB            # data, models, outputs
bash run.sh setup                       # venv + ImageNet latents + models + FID assets; skip what already exists
bash run.sh test                        # must end with TEST_OK
export ENABLE_WANDB=1 WANDB_PROJECT=... WANDB_ENTITY=...   # optional, after `wandb login`
setsid nohup bash run.sh all > $ROOT/u1pf_v2_400k.log 2>&1 < /dev/null &
```

- `run.sh all` trains to each milestone, scores it on all GPUs, then goes on. After any stop, run the same command again: it resumes from `latest.pt` (written every 2,500 steps, local only) and skips finished cells.
- Already have `$ROOT` from `2026-12-25_1stage_online_prior_100k`? Use the same `ROOT`; data, models and venv are shared, outputs are not.
- It uses 1, 2, 4 or 8 GPUs, whatever is visible. The batch stays 256 in total.
- If `run.sh` says NCCL hung, set `NCCL_SO` to the `libnccl.so.2` of `nvidia-nccl-cu12==2.27.5`.

Upload the four milestones, logs and tables from outside the training process (async, checks sizes at the end):

```bash
export WORK=$ROOT/work_u1pf_v2_b_400k OUT=$ROOT/out_u1pf_v2_b_400k
HF_TOKEN_FILE=~/.hf_token setsid nohup $ROOT/venv/bin/python hf_sidecar.py u1pf_v2_b_400k --repo USER/REPO --prefix u1pf_v2_b_400k > $ROOT/sidecar.log 2>&1 < /dev/null &
touch $OUT/SIDECAR_FINISH               # after ALL_DONE: last pass, then SIDECAR_DONE ... all sizes match
```

## Recipe

| | 0–5K | 5K–50K | 50K–55K | 55K–400K |
|---|---|---|---|---|
| DINO (last 4 blocks, lr 2e-5) | frozen | trained | frozen | frozen |
| CLS seen by the image pass | noise `t_c = t` | noise `t_c = t` | `t_c`: `t` → 0 | clean |
| λ of the prior loss | 0 → 0.05 in 1K | 0.05 | 0.05 → 0.20 | 0.20 |
| Prior-forcing share | 0 | 0 | 0 → 0.5 | 0.5 |

- The prior loss always gets `c0.detach()`: it never changes DINO. There is no semantic loss.
- Prior-forcing: `s ~ U(0.05, 0.30)`, one no-grad step of the EMA prior, the estimate is put back on the RMS of the real CLS, then given to the image pass.
- After 50K DINO has no gradient, lr 0 and AdamW skips it. Its checksum is stored in `dino_freeze_checksum.json` and checked every 5K steps and at every restart.

## Outputs

`$ROOT/work_u1pf_v2_b_400k/u1pf_v2_b_400k/`: `checkpoints/`, `train_log.csv`, `diag.jsonl`. `$ROOT/out_u1pf_v2_b_400k/`: `REPORT.md`, `u1pf_v2_b_400k/fid.csv`, `val_t.jsonl`, `latency.jsonl`, `logs/`.

`diag.jsonl`, every 5K steps on 2,048 fixed validation images: image loss with clean and noisy CLS, prior loss (`*_raw`: live weights; without it: EMA), `grad_ratio_eff` = prior / image gradient norm on the shared blocks **after λ** (should stay below 1; the log prints `[WARN]` otherwise), `cos_to_frozen_mean`, `mu_effective_rank`, `raw_global_rms`.

All cells use a clean CLS from the first image step (α = ∞), sampled first by the EMA prior. `w` is the Prior-CFG scale. FID, sFID, IS, Precision and Recall are always written.

| Step | n | Euler-10 | Euler-5 | SDE-250 |
|---|---|---|---|---|
| 50K | 10K | real CLS, w 1, 1.75 | | |
| 100K | 10K | real CLS, w 1, 1.5, 1.75, 1.75 Heun-20 prior | w 1.5, 1.75 | real CLS, w 1, 1.5, 1.75 |
| 200K | 10K | real CLS, w 1, 1.5, 1.75 | w 1.5, 1.75 | w 1, 1.5, 1.75 |
| 400K | 50K | w 1, 1.5, 1.75, Heun-20 prior 1.5 and 1.75 | w 1, 1.5, 1.75 | w 1, 1.5, 1.75, and w 1.5 + class-CFG 1.5 at t ≤ 0.85 |
| 400K | 10K | real CLS | | real CLS |

FID-10K and FID-50K are not comparable.
