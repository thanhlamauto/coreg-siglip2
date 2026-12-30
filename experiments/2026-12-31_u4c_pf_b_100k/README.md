# REVO Pure Unified `U4C-PF`, SiT-B/2, 0 → 100K

Ablation against `U1-PF v2` (`../2026-12-30_u1pf_v2_400k`) at 100K: the one 768-d CLS becomes a 2×2 grid of four 192-d tokens (`4 × 192 = 768` numbers). One network draws the image and, on the four tokens, also predicts their velocity (the prior).
ImageNet 256×256, global batch 256, seed 0. Extra parameters: 336,000 (prior gate) + 148,224 (`spatial_proj`).

## Run

```bash
export ROOT=/path/with/300GB            # the $ROOT of 2026-12-30_u1pf_v2_400k: data, models, venv and FID assets are reused
export LOCAL_ONLY=1                     # no W&B, no upload; leave it out to use ENABLE_WANDB=1 WANDB_PROJECT=... WANDB_ENTITY=...
bash run.sh setup                       # skips what already exists
bash run.sh test                        # must end with TEST_OK
setsid nohup bash run.sh all > $ROOT/u4c_pf_b_100k.log 2>&1 < /dev/null &
```

- `all` trains to 50K and 100K, scores each on all GPUs and writes `$ROOT/out_u4c_pf_b_100k/u4c_pf_b_100k_results.tar.gz` (tables and logs, no checkpoints; `bash run.sh pack` makes it at any time).
- After any stop run the same command again: it resumes from `latest.pt` (every 2,500 steps) and skips finished cells.
- 1, 2, 4 or 8 GPUs; the batch stays 256 in total. If NCCL hangs, set `NCCL_SO` to the `libnccl.so.2` of `nvidia-nccl-cu12==2.27.5`.
- `run.sh test` on a machine without a GPU runs only the unit tests.
- Optional upload from outside the training process: `hf_sidecar.py u4c_pf_b_100k --repo USER/REPO --prefix ...` with `WORK` and `OUT` set as in the previous package.

## Tokens

1. DINOv2-B/14 with 4 trainable last blocks → 256 patch tokens after the final norm → mean of each 8×8 quarter, order TL, TR, BL, BR → `u = h + mu_delta(h)`, `(B, 4, 768)`.
2. Frozen PCA to 192 numbers, fitted before step 0 on 4,096 fixed training images through frozen DINO: `z = ((u − mean) @ W) / scale`. No whitening: one global `scale` puts the mean token RMS on the mean RMS of the frozen CLS. It is stored in `work_u4c_pf_b_100k/pca_2x2_192.pt` and inside every checkpoint.
3. Each token of each image is put on the RMS of its own frozen reference token.
4. Image pass: four prepended tokens (`cls_projectors2` → `wg_norm` + fixed 2×2 sin-cos position), and a zero-initialised `spatial_proj` that adds each token to the 64 image tokens of its quarter before block 0.
5. Prior pass: the same 12 blocks with full self-attention over the 4 tokens, one noise level per image, always on `z.detach()`.

Between the modules `z` is one flat vector `(B, 768)`, so the noise of every sample, the samplers and the scoring are those of `U1-PF v2`.

## Recipe

| | 0–5K | 5K–50K | 50K–55K | 55K–100K |
|---|---|---|---|---|
| DINO (last 4 blocks, lr 2e-5) | frozen | trained by the image loss and indirect REPA | frozen | frozen |
| noise on `z` in the image pass | `t_c = t` | `t_c = t` | `t` → 0 | clean |
| λ of the prior loss | 0 → 0.05 in 1K | 0.05 | 0.05 → 0.20 | 0.20 |
| Prior-forcing share, `s ~ U(0.05, 0.30)` | 0 | 0 | 0 → 0.5 | 0.5 |

**Three settings differ from the `U1-PF v2` package, not one.** Besides the tokens, this experiment uses `k_times = 4` (there 8) and a gate EMA of 0.999 (there 0.9999), as specified for it. To change only the tokens, set `--prior-k-times 8 --ema-prior 0.9999` in `run.sh` before step 0.

λ is never adjusted automatically; the log prints `[WARN]` when `grad_ratio_eff ≥ 1`. After 50K the checksum in `dino_freeze_checksum.json` is checked every 5K steps and at every restart.

## Scores (10K images; FID, sFID, IS, Precision, Recall)

| Step | Euler-10 | Euler-5 | SDE-250 |
|---|---|---|---|
| 50K | real z, w 1, 1.75 | | |
| 100K | real z, w 1, 1.35, 1.5, 1.75, and 1.75 with an Euler-50 prior | w 1.5, 1.75 | real z, w 1, 1.35, 1.5, 1.75 |

The prior is sampled first with Heun-20; the image pass then gets clean tokens at every step. `REPORT.md` puts the 100K rows next to `U1-PF v2`; the column of `U4-PF (4 × 768)` is empty until `REF` in `report.py` is filled in. `latency.jsonl` compares the Heun-20 prior with one SiT-B/2 step at batch 1 and 64.

`diag.jsonl`, every 5K steps on 2,048 fixed validation images: all signals of `U1-PF v2`, plus `pca_var_explained`, `pca_scale`, `z_erank_flat`, `z_erank_quad`, `inter_quad_cos` (1 = the four tokens are the same), `val_img_clean_ema`, `val_img_noisy_ema`, `val_img_null_ema` (pure-noise tokens), `val_prior_ema`, `grad_ratio_eff`.
