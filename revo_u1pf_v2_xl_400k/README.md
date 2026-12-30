# REVO Pure Unified U1-PF v2 on SiT-XL/2, 0 → 400K

One network makes the image and its own CLS prior. ImageNet 256×256, global batch 256, seed 0, one node with 1, 2, 4 or 8 GPUs of 80 GB or more.

## Run

```bash
export ROOT=/big/disk/revo_xl            # 230 GB free: 80 GB downloads, 55 GB checkpoints, FID samples
export HF_TOKEN=...                      # write access to $HF_REPO
export WANDB_API_KEY=...
bash run_xl_400k.sh smoke                # foreground, wait for SMOKE_OK
bash run_xl_400k.sh run400k              # background: training, milestones, the 400K table, uploads
bash run_xl_400k.sh status
```

`stop` stops the job. The same `run400k` command continues from the last 2,500 steps and skips finished evaluations. `eval400k` redoes only the 400K table.

| variable | default |
|---|---|
| `LOCAL_ONLY=1` | set it before `smoke` when the machine cannot upload to Hugging Face or log to W&B: no keys are needed, all results stay in `$ROOT`, and `pack` makes one small archive to send back |
| `HF_REPO`, `HF_PREFIX` | `LamTNguyen/revo-sitb-200k` (private), `runs/u1pf_v2_xl_400k` |
| `WANDB_BASE_URL`, `WANDB_ENTITY`, `WANDB_PROJECT` | CoreWeave Forge `https://api.forge.coreweave.com`, `icml_repa`, `ICML-REPA`. For wandb.ai: `https://api.wandb.ai` and your own entity |
| `DATA_DIR`, `ADM_DIR`, `EVAL_DIR`, `PYBIN` | inside `$ROOT`; point them to existing copies to skip downloads |
| `MICRO_BS` | chosen by `smoke` (per GPU, the global batch stays 256) |
| `ADM_BACKEND` | chosen by `smoke`: `tf` (original ADM evaluator) if it works here and agrees with the PyTorch port, else `torch` |
| `NO_WAIT=1` | start although other processes use the GPUs |

## Method

- **Network.** SiT-XL/2 (hidden 1152, depth 28, heads 16, `encoder_depth` 8) with one CLS token. No semantic loss: `final_linear_cls` is never computed.
- **Target.** DINOv2-B/14, split. `repa_tail` is always frozen (256 REPA patches and the reference RMS). `vreg_tail` (last 4 blocks) learns from 5K to 50K at 2e-5, then it is frozen, leaves the optimizer, and its SHA-256 is checked at every restart and diagnostic.
- **Pass 1.** Image velocity + 0.5 × REPA. On 10% of the images the label becomes 1000 and the CLS becomes `null_cls_emb`, together, after the CLS input is built.
- **Pass 2.** The same 28 blocks predict `eps_c - c0` on one token through `PriorGate`. `c0` is detached; 8 noise draws per image; label dropout 0.10. New parameters: 2,366,592 + 768 = 2,367,360.
- **0–50K.** `t_c = t_x`, lambda 0 → 0.05 in 1K steps. At step 2,500 the gradient ratio on the shared blocks is measured once; outside [0.05, 1.20], lambda is multiplied by a factor (within [0.25, 4]) that brings it to 0.35, for the whole run.
- **50K–400K.** Over 50K–55K: lambda 0.05 → 0.20, CLS noise → 0, prior forcing → 50% of the images (s in [0.05, 0.30], EMA prior, RMS restored).

## Evaluation

Euler or SDE-250 image sampler, clean CLS at every step, prior Heun-20 unless the row says Heun-10. All five ADM metrics.

| step | cells |
|---|---|
| 50K, 100K, 300K | FID-10K, Euler-10: real CLS, prior w = 1, 1.5, 1.6, 1.75 |
| 200K | the same + SDE-250: w = 1, 1.6 |
| 400K, sweep | FID-10K, SDE-250: w = 1.35, 1.5, 1.6, 1.75, and Joint-CFG on t in [0.05, 0.75]: (w 1.35, scale 1.5), (w 1.5, scale 1.75) |
| 400K, final | FID-50K. SDE-250: w = 1, the best w and the best Joint-CFG setting of the sweep. Euler-50: w = 1.6. Euler-10: w = 1.6, 1.75, 1.6 with Heun-10. Euler-5: w = 1.75. FID-10K with real CLS: Euler-10, SDE-250. Latency |

- The real-CLS cells use 10 training images per class unless `eval_assets/in1k_val_10k_bal.pt` exists.
- `cfg_y` (drop only the label) is supported by the samplers but has no cell: the network never sees "no label, real CLS" in training.
- `REPORT.md` has every cell, `SUMMARY_u1pf_v2_xl_400k.md` the 400K table next to published numbers.

## Files

`train_xl.py` trainer, `models_fast.py` SiT and DINO, `unified.py` prior, joint dropout and schedules, `p211_samplers.py` image samplers, `eval_xl.py` evaluation and report, `hf_sidecar.py` uploads from outside the training processes, `test_unit.py`, `test_ddp.py`, `check_smoke.py` tests.

Logs are in `$ROOT/u1pf_v2_xl_400k/logs` and `$ROOT/u1pf_v2_xl_400k/results/logs`.
