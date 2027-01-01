# REVO-T2I-B/2 against Table 4 of RAD, 0 → 400K

**This folder trains one model: REVO-B/2.** Text-to-image at 256×256 on BLIP3o (JourneyDB + short-caption, 9.0M images), the protocol of RAD (arXiv:2611.38485), Table 4: SiT-B/2, global batch 256, 400K steps, one node with 1, 2, 4 or 8 GPUs. The published numbers to compare with:

| Table 4, B/2, no guidance | FID-50K | GenEval |
|---|---|---|
| REPA | 10.77 | 0.138 |
| RAD | 8.42 | 0.166 |

## Run (for the agent on the training machine)

```bash
git clone https://github.com/thanhlamauto/coreg-siglip2 && cd coreg-siglip2/revo_t2i_b2_rad_400k
export ROOT=/big/disk/revo_t2i        # 620 GB free: 331 GB images, about 150 GB latents, checkpoints, samples
bash run.sh run400k                   # background, returns at once, does everything
bash run.sh status                    # progress and hours left
```

`run400k` runs a smoke test first (about 15-30 minutes with the installation). If it passes, the download, the latent cache, the training and all evaluations follow without a question. If it fails, the long run does not start. The code was tested on CPU only, so this smoke test is its first run on a GPU.

1. Keep `ROOT` exported in every shell. Check `status` after 30 minutes, then about once an hour.
2. `run400k: RUNNING`: nothing to do. `finished, exit code 0`: run `bash run.sh pack` and give the user the path of the archive.
3. Any other exit code: read the end of `$ROOT/runs/logs/run400k.log` and the log it names. For a machine problem (disk, network, out of memory, a killed process), fix it and run `bash run.sh run400k` again: it continues from the last 2,500 steps and skips what is finished.
4. Stop and report to the user, without changing the method or the hyperparameters, when the log says `Non-finite loss`, `compiled gradients differ`, `cached latents do not match` or `DINO moved`, or when `dino_erank` in `train/diag.jsonl` falls below 20.

- No Hugging Face or W&B account is needed and nothing is uploaded. `export HF_TOKEN=...` only helps when anonymous downloads are rate-limited.
- `stop` stops the job. `eval400k` computes only the scores that are missing.
- The environment is created in `$ROOT/venv` (torch 2.7.1, cu128). `PYBIN`, `DATA_DIR`, `LATENT_DIR`, `MICRO_BS`, `NUM_WORKERS` and `NCCL_SO` can be set from outside. The job refuses to start while other processes use the GPUs; `NO_WAIT=1` overrides that.

## What to look at

| step | expected |
|---|---|
| 5K–50K | `dino_erank` stays far from 1 (a collapse is below about 20); `cos_to_orig_dino` falls slowly |
| from 50K | `val_img_clean_ema` clearly below `val_img_null_ema`: the CLS helps the image |
| whole run | `val_img_clean_ema` and `val_prior_ema` do not rise for several diagnostics in a row (overfitting) |
| 100K, 200K | FID-10K and GenEval. FID-10K is higher than FID-50K: do not compare it with Table 4 |
| 400K | `e50_w1` belongs next to Table 4 |

Diagnostics are in `$ROOT/runs/revo/train/diag.jsonl`, sample grids in `$ROOT/runs/revo/train/samples`, all tables in `$ROOT/runs/REPORT.md`.

## Comparing with Table 4

- RAD samples its 50K reference images from the training set and has not published them. `build_ref50k.py` draws our own 50K with a fixed seed, so treat small FID differences from Table 4 with care.
- Optional, later, and only if the user asks: `bash run.sh run400k repa` trains the REPA-B/2 baseline on the data already on disk. If it lands near 10.77 / 0.138, the protocol matches the paper.
- `w_prior` = 1 means no guidance. Rows with `w_prior` 1.5 and 1.75 guide the CLS prior and must be reported as guided.
- FID, sFID, IS, precision and recall use the PyTorch port of the ADM evaluator (`adm_torch.py`).
- GenEval uses the rules of the original code with the Hugging Face copy of the Mask2Former detector, so small differences from published numbers are possible.

## Method

- **Text.** Frozen Qwen3-0.6B, 64 tokens, in context and pooled into adaLN. Captions are dropped with probability 0.1.
- **Latents.** `sd-vae-ft-mse`. `cache_latents.py` stores mean and std of every image once; training draws fresh VAE noise every time. Each rank checks a batch of cached latents against fresh ones before it starts.
- **Image.** Image velocity loss + 0.5 × REPA at block 4 (frozen DINOv2-B/14).
- **CLS.** One CLS token from the last 4 blocks of DINOv2-B/14: fixed until 5K, trained at 2e-5 until 50K, then frozen. The same SiT blocks learn the CLS prior given the text (`PriorGate`, 1.8M parameters). From 50K to 60K the CLS input becomes clean and half of the images switch to the prior's own CLS (prior forcing, s in [0.05, 0.30]); the prior weight goes from 0.05 to 0.20 between 50K and 55K.
- **Held-out set.** 1,024 images. Every training sample with one of their captions is skipped.

## Files

`run.sh`, `env.sh`; `train_t2i.py` trainer; `t2i_model.py` network, prior, samplers; `dino.py`; `blip3o_data.py` loader and encoders; `fetch_blip3o.py`, `build_ref50k.py`, `cache_latents.py` data; `eval_t2i.py`, `score_adm.py`, `adm_torch.py`, `geneval_score.py` evaluation; `report.py`, `check_smoke.py`; `test_unit.py`, `test_e2e_cpu.py` (CPU tests).
