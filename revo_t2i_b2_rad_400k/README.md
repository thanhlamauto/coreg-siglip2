# REVO-T2I-B/2 against Table 4 of RAD, 0 → 400K

Text-to-image at 256×256 on BLIP3o (JourneyDB + short-caption, 9.0M images), the protocol of RAD (arXiv:2611.38485), Table 4. Two models with the same code, data, seed and evaluation: **REVO-B/2** (ours) and **REPA-B/2** (the baseline). SiT-B/2, global batch 256, 400K steps, one node with 1, 2, 4 or 8 GPUs.

| Table 4, B/2, no guidance | FID-50K | GenEval |
|---|---|---|
| REPA | 10.77 | 0.138 |
| RAD | 8.42 | 0.166 |

**Status: tested on CPU only (small model, stand-in encoders). Nothing here has run on a GPU yet, so wait for `SMOKE_OK` before the long run.**

## Run

```bash
git clone https://github.com/thanhlamauto/coreg-siglip2 && cd coreg-siglip2/revo_t2i_b2_rad_400k
export ROOT=/big/disk/revo_t2i        # 620 GB free: 331 GB images, about 150 GB latents, checkpoints, samples
bash run.sh smoke                     # foreground. Ends with SMOKE_OK and an estimate of the hours
bash run.sh run400k                   # background: data, reference, latent cache, REVO, then REPA, all evaluations
bash run.sh status
bash run.sh pack                      # one small archive to send back (also made at the end)
```

- No Hugging Face or W&B account is needed and nothing is uploaded. `export HF_TOKEN=...` only helps when anonymous downloads are rate-limited.
- `run400k revo` or `run400k repa` runs one model. Two machines can each take one: both draw the same reference images.
- `stop` stops the job. The same `run400k` command continues from the last 2,500 steps and skips finished tars and evaluations.
- `eval400k revo|repa` computes only the scores that are missing.
- The environment is created in `$ROOT/venv` (torch 2.7.1, cu128). `PYBIN`, `DATA_DIR`, `LATENT_DIR`, `MICRO_BS`, `NUM_WORKERS` and `NCCL_SO` can be set from outside. `NO_WAIT=1` starts although other processes use the GPUs.

**After `smoke`, please send back the printed JSON** before starting the long run.

## What to look at

| step | expected |
|---|---|
| 5K–50K | `dino_erank` stays far from 1 (a collapse is below about 20); `cos_to_orig_dino` falls slowly |
| from 50K | `val_img_clean_ema` clearly below `val_img_null_ema`: the CLS helps the image |
| whole run | `val_img_clean_ema` and `val_prior_ema` do not rise for several diagnostics in a row (overfitting) |
| 100K, 200K | FID-10K and GenEval. FID-10K is higher than FID-50K: do not compare it with Table 4 |
| 400K | `e50_w1` of REVO and `e50` of REPA belong next to Table 4 |

Diagnostics are in `$ROOT/runs/*/train/diag.jsonl`, sample grids in `train/samples`, all tables in `$ROOT/runs/REPORT.md`.

## Comparing with Table 4

- RAD samples its 50K reference images from the training set and has not published them. `build_ref50k.py` draws our own 50K with a fixed seed. **Our REPA run is the check of the protocol**: if it lands near 10.77 / 0.138, the comparison with RAD is fair; if not, compare REVO only with our REPA.
- `w_prior` = 1 means no guidance. Rows with `w_prior` 1.5 and 1.75 guide the CLS prior and must be reported as guided.
- FID, sFID, IS, precision and recall use the PyTorch port of the ADM evaluator (`adm_torch.py`).
- GenEval uses the rules of the original code with the Hugging Face copy of the Mask2Former detector, so small differences from published numbers are possible.

## Method

- **Text.** Frozen Qwen3-0.6B, 64 tokens, in context and pooled into adaLN. Captions are dropped with probability 0.1.
- **Latents.** `sd-vae-ft-mse`. `cache_latents.py` stores mean and std of every image once; training draws fresh VAE noise every time. Each rank checks a batch of cached latents against fresh ones before it starts.
- **Both models.** Image velocity loss + 0.5 × REPA at block 4 (frozen DINOv2-B/14).
- **REVO.** One CLS token from the last 4 blocks of DINOv2-B/14: fixed until 5K, trained at 2e-5 until 50K, then frozen. The same SiT blocks learn the CLS prior given the text (`PriorGate`, 1.8M parameters). From 50K to 60K the CLS input becomes clean and half of the images switch to the prior's own CLS (prior forcing, s in [0.05, 0.30]); the prior weight goes from 0.05 to 0.20 between 50K and 55K.
- **Held-out set.** 1,024 images. Every training sample with one of their captions is skipped.

## Files

`run.sh`, `env.sh`; `train_t2i.py` trainer; `t2i_model.py` network, prior, samplers; `dino.py`; `blip3o_data.py` loader and encoders; `fetch_blip3o.py`, `build_ref50k.py`, `cache_latents.py` data; `eval_t2i.py`, `score_adm.py`, `adm_torch.py`, `geneval_score.py` evaluation; `report.py`, `check_smoke.py`; `test_unit.py`, `test_e2e_cpu.py` (CPU tests).
