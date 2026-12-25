# AGENT.md — `2026-12-25` 1-Stage Decoupled Co-Evolution (`Option 1 + 13.53M Online Detached Prior`)

This folder is a **self-contained, 100%-offline** campaign implementing **1-Stage Decoupled Co-Evolution** with an **exact `13,526,528`-parameter Online Detached Flow Prior** (`Option 1: p_drop_c = 0.0`). There is **NO Stage 2A/2B/2C post-hoc waiting step** — every checkpoint (`50K, 100K`) is directly evaluable with both unguided generation and **zero-NFE `Prior-CFG` (`+0 SiT NFEs`)**.

---

## 1. Scientific Motivation & Exact Design

Why this run exists (grounded in `P17v2`, `P19`, and the `100K` Oracle/Prior sweep):
- **Frozen `REG` (`P19`) hits a low Oracle ceiling and does NOT benefit from Stage 2C** (`50K`: `s2c_e5_a8=103.34` vs `head=97.65`; `400K`: `s2c_e250_a8=21.01` vs `head=8.92`) because Frozen DINOv2 `[CLS]` has a flat noisy spectrum (`eRank_PR ≈ 464`) and repeats class label `y`.
- **Co-evolved `IO-SC` (`P17v2`) raises the ceiling dramatically** (`100K` `Oracle`: **`SDE-250 = 21.5`, `Euler-5 = 32.6`**, already beating Frozen `REG 400K` `Oracle Euler-5 = 48.07` with `4×` fewer steps!) while compressing `eRank_PR` from `464 → 104–130`.
- **The ONLY bottleneck in `P17v2 100K` (`36.94` FID-50K) was the tiny post-hoc `70s` Prior (`500K` pairs).** Upgrading data/steps to `1.27M` pairs & `100K` steps already pulled `Euler-5 α=1` from `53.0 → 48.5` (`w=1`) and **`17.0` (`Prior-CFG w=3`, `+0 SiT NFEs`!)**.
- **This campaign moves that exact `13.53M` prior ONLINE into 1 single training stage**, seeing the full `1.28M` ImageNet stream continuously with **two-timescale tracking (`lr_prior=3e-4` constant vs `lr_dino=2e-5`, `EMA_prior=0.999`)**.

### Exact Model & Optimization Spec (`Option 1 + 13.53M Online Prior`)
| Component | Spec | LR / Schedule | EMA | Gradient Routing |
|---|---|---|---|---|
| **Frozen DINOv2-B/14 trunk** (`blocks 0..7` + `repa_tail`) | `eval()`, `no_grad()` | — | — | None |
| **Adaptive DINO tail** (`blocks 8..11 + norm + mu_head` + per-sample `SC`) | Skipped during `0→5K` warmup | `lr_dino=2e-5` (constant post-warmup) | Saved directly | `L_img` (+ indirect REPA). **`0.000` `L_sem`, `0.000` `L_prior`** |
| **Generator (`SiT-B/2` or `SiT-XL/2` REG backbone)** | `compute_v_cls=False` (`final_linear_cls` stays exact `0.0`) | `lr_sit=1e-4` (constant), `wd=0` | `0.9999` | `L_img + 0.5 * L_repa` (`p_drop_c=0.0`, `p_drop_y=0.10`) |
| **Online Detached Flow Prior (`AdaLNResMLPPrior`)** | `hidden=1024, cond=256, mlp=512, depth=6, p_drop_y=0.10` (**`13,526,528`** params) | **`lr_prior=3e-4` (constant)**, `wd=1e-4`, `clip=1.0`, **`K=4`** time-samples/step (`bs_prior=1024`) | **`0.999`** (1K-step window, **NEVER `0.9999`!**) | Trained strictly on **`c0.detach()`** via separate `backward()` & separate `AdamW` |

### Zero-Waste Computation-Path Guarantees
- `0→5K` warmup: `vreg_tail` fwd/bwd physically skipped (`diff == 0.0`, `0` AdamW entries at step `5000`).
- Post-warmup: `MainNoClsWrapper` physically skips `final_linear_cls`, `eps_c - c0`, `L_sem`, and `log_sigma_head` (`final_linear_cls` checksum == `0.0` at exit).
- Separate DDP wrappers (`ddp_sit_active`, `ddp_vreg_active`, `ddp_prior`) with `bf16_compress_hook` + `no_sync()` on non-final microbatches + `torch.compile` (**with `torch._dynamo.config.optimize_ddp = False`** to prevent 41.5% gradient corruption under `torch.compile(DDP)`).
- Offline by default; set `ENABLE_WANDB=1` + `WANDB_PROJECT` / `WANDB_ENTITY` / `WANDB_RUN_NAME` / `WANDB_ID` to enable fault-tolerant rank-0 W&B logging (HF remains strictly offline inside training; `dist.destroy_process_group()` runs before `wb_run.finish()`).

---

## 2. Quickstart Commands

Reuses all heavy read-only `$ROOT` assets (`in1k_wds`, `hf`, `repos`, `adm`, `eval_assets`, `refs`, `venv`, `venv_adm`, `adm_cache`) from `2026-12-23_nolsem_sc_100k`. Outputs are isolated in `$ROOT/work_20261225` and `$ROOT/out_20261225`.

```bash
cd experiments/2026-12-25_1stage_online_prior_100k

# 1. CPU self-test (exact 13.53M params, zero grad leak, warmup/post-warmup invariants, Prior-CFG, DAG)
ROOT=/path/to/data bash run.sh selftest

# 2. Fast GPU smoke test (20 train steps + minimal N=64 eval)
ROOT=/path/to/data bash run.sh online_13m_b test

# 3. Full run: SiT-B/2 0 -> 100K + full 50K & 100K eval (zero Stage 2!)
ROOT=/path/to/data bash run.sh online_13m_b all

# Optional: run train only, then eval separately, or monitor status/report
ROOT=/path/to/data bash run.sh online_13m_b train
ROOT=/path/to/data bash run.sh online_13m_b eval
ROOT=/path/to/data bash run.sh status
ROOT=/path/to/data bash run.sh report

# Optional: SiT-XL/2 (675M backbone -> 13.53M prior is only +2.0% params, ~0.11% FLOPs!)
ROOT=/path/to/data bash run.sh online_13m_xl all

# CoPrior-B/2 400K: 30.86M Online Prior + 10K frozen-DINO cosine cooldown (1e-5 min LR) + FID-50K eval
ENABLE_WANDB=1 WANDB_PROJECT=ICML-REPA WANDB_ENTITY=icml_repa \
  WANDB_RUN_NAME=coprior_30m_b_400k WANDB_ID=coprior-30m-b-400k-s0 \
  ROOT=/path/to/data bash run.sh coprior_30m_b_400k all
```

### Resuming / Checking Zero-Lag
- Training automatically resumes from `$WORK/online_13m_b/checkpoints/latest.pt` (saves `model`, `ema`, `vreg_tail`, `prior`, `ema_prior`, `prior_cfg`, `opt`, `opt_prior`, per-rank RNG) every `2,500` steps + milestone checkpoints at `50K, 100K`.
- **Optional zero-lag audit** (freeze DINO at `100K`, fine-tune a copy of `ema_prior` for `+5K` steps on `200K` extracted pairs):
  ```bash
  source ./env.sh
  "$PYBIN" online_prior.py finetune-audit \
    --ckpt "$WORK/online_13m_b/checkpoints/0100000.pt" \
    --data-dir "$DATA_DIR" \
    --audit-real "$OUT/online_13m_b/oracle_c0_real_100k.pt" \
    --out-dir "$OUT/online_13m_b/zero_lag_100k"
  ```

---

## 3. Evaluation Matrix (`jobs_20261225.py`, 100% Automatic)

### A. `SiT-B/2` (`O1B`, `26` jobs/run: `6` at `50K`, `20` at `100K`)
**`50K` (`6` jobs, all `FID-10K`):**
1. **Prep (`2`)**: `oracle_prep` (`oracle_c0_real_50k.pt`), `export_c0 w=1.0` (`c0_gen_10k_w1.pt` + `prior_dist_audit_50k.json`).
2. **Oracle (`1`)**: `Euler-5 (α=1)`.
3. **Online Prior `w=1.0` (`3`)**: `Euler-5 (α=1, 8)`, `SDE-250 (α=1)`.

**`100K` (`20` jobs):**
1. **Prep (`7`)**: `anatomy_100k`, `oracle_prep`, `export_c0 10K` for `w ∈ {1.0, 1.5, 2.0, 3.0}` (+ `prior_dist_audit_100k.json` on `w=1.0`), and `export_c0 50K` for `w=1.0`.
2. **Oracle (`2`, `FID-10K`)**: `Euler-5 (α=1)`, `SDE-250 (α=1)`.
3. **Online Prior `w=1.0` (`5`)**: `Euler-5 (α=1, 8)`, `SDE-250 (α=1, 4)` (`FID-10K`), plus **`SDE-250 (α=1)` (`FID-50K`)**.
4. **`Prior-CFG` (`+0 SiT NFEs`, `5`, `FID-10K`)**: `Euler-5 (α=1)` × `w ∈ {1.5, 2.0, 3.0}`, **`SDE-250 (α=1)` × `w ∈ {1.5, 2.0}`**.
5. **`CFG_c` (`1`, `FID-10K` + `--clip-div`)**: `Euler-5 (α=8)` at `w=2.0` on `Online Prior w=1.0`.

### B. `SiT-XL/2` (`O1XL`, `100K`-only, exact `5` `FID-50K` cells, sharded multi-GPU)
Automatically shards every `FID-50K` cell across all visible GPUs (`EVAL_SHARDS=$NG` exported by `run.sh`; bit-exact per-index noise & SDE seeds, `--compile-eval` enabled, race-free `fcntl`-locked `adm_cached.py`, automatic GPU→CPU ADM fallback on CUDA/CUDNN launch errors):
1. **Prep (`2` jobs)**: `export_c0 50K w=1.0` (`c0_gen_50k_w1.pt`), `export_c0 50K w=1.5` (`c0_gen_50k_w1p5.pt`).
2. **`5` `FID-50K` cells (`7` jobs @ `EVAL_SHARDS=1`, `27` @ `4`, `47` @ `8`):**
   - `SDE-250, α=1` (`Online Prior w=1.0`, unguided)
   - `SDE-250, α=8` (`Online Prior w=1.0`, unguided)
   - `SDE-250, α=8` (**`Prior-CFG w=1.5`**, `+0 SiT NFEs`)
   - `Euler-2, α=8` (`Online Prior w=1.0`, unguided)
   - `Euler-3, α=8` (`Online Prior w=1.0`, unguided)

### C. `CoPrior-B/2 400K` (`COPRIOR_B400K`, `30.86M` Prior + `10K` Cooldown, all `FID-50K`)
- Training: `SiT-B/2`, `400K` steps + `10K` frozen-DINO prior-only cosine cooldown (`3e-4 → 1e-5`). Saves resumable `0050000.pt`, `0100000.pt`, `0200000.pt`, `0400000_precooldown.pt`, `0400000.pt` (with cooled-down `ema_prior`), plus `latest.pt` every `2,500` steps.
- Eval (`20` jobs @ `EVAL_SHARDS=1`, **`72` jobs @ `EVAL_SHARDS=4`**, `--compile-eval` enabled):
  - **`50K / 100K / 200K`**: each runs `export_c0 50K w=1.0` + `SDE-250, α=1, w=1.0` (`FID-50K`).
  - **`400K`**: `4` `export_c0 50K` (`w ∈ {1.0, 1.5, 2.0, 3.0}`) + `10` sharded `FID-50K` cells:
    - Table 1A (`w=1`): `SDE-250 α=1`, `SDE-250 α=4`
    - Table 1B (`Prior-CFG`, 1× SiT NFE): `SDE-250 α=1` × `w ∈ {1.5, 2.0, 3.0}`
    - Table 2 (few-step, `α=8`): `Euler-5` (`w=1.0, 2.0, 3.0`), `Euler-3` (`w=2.0`), `Euler-2` (`w=2.0`)

---

## 4. Reference Baselines & Key Files to Send Back

| Reference (`SiT-B/2`, ImageNet-256) | `SDE-250 α=1` | `Euler-5 α=1` (`w=1`) | `Euler-5 α=1` (`Prior-CFG w=3`) |
|---|---|---|---|
| `CoREG-Full 100K` (`RMS=2.71, eR=17`) | `27.71` (`FID-50K`) | — | N/A |
| `REG 100K` | `36.10` (`FID-50K`) | — | N/A |
| `P17v2 2-stage 100K` (`13.5M` post-hoc `500K`) | `36.94` (`FID-50K`) | `53.0` (`FID-10K`) | `19.5` (`FID-10K`) |
| `P17v2 2-stage 100K` (`13.5M` post-hoc `1.27M/100K`) | — | `48.5` (`FID-10K`) | `17.0` (`FID-10K`) |
| `P17v2 100K Oracle` (`c0` real) | `21.5` (`FID-10K`) | `32.6` (`FID-10K`) | — |

**Deliverables to send back (`$OUT/` & `$WORK/`):**
- `$OUT/REPORT.md`
- `$OUT/online_13m_b/fid_50k.csv`, `fid_100k.csv`, `prior_dist_audit_50k.json`, `prior_dist_audit_100k.json`, `anatomy_100k.json`
- `$WORK/online_13m_b/diag.jsonl`, `train_log.csv`, `config.json`
- (Same for `online_13m_xl` if run.)

**Expected Wall-Clock (`SiT-B/2`, `0 → 100K`):** ~`6.5–7.5 h` on `2× RTX 5090` (~`3.5–4.5 h` on `4× RTX 5090`); `eval` (`26` jobs) ~`35–45 min` on `4× RTX 5090`.
