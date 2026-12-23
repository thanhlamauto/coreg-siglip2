# AGENT.md — `2026-12-23_nolsem_sc_100k` Operational & Scientific Handbook

Read this document end-to-end before launching any job. Everything in this folder is **self-contained**, **100% offline during training & evaluation**, **resumable on any GPU count (1, 2, 4, or 8 A100/H100)**, and uses **physical computation-path removal** whenever a component is disabled (never computing unused heads/branches behind `lambda=0` or `beta=0`).

---

## 1. Scientific Goals & Exact Experiment Matrix

Reference baselines (`SiT-B/2`, ImageNet-256, `SDE-250 FID-50K` @ `100K`):
- **REG-B 100K:** `FID-50K = 36.10`
- **CoREG-Full-B 100K:** `FID-50K = 27.71`

| Command (`run.sh <exp>`) | Key | Backbone | Steps | Objective / Gradient Routing | Stage 2 Branches |
|---|---|---|---|---|---|
| `run1_b` | `R1B` | `SiT-B/2` | **`0 → 100K`** (from scratch; optional `RESUME_P17=1` resumes `50K`) | `No-L_sem + SC` (1 fwd / 1 bwd; indirect `L_REPA → DINO` allowed) | `2A`, `2B` (`105K/110K/115K`, `β=0.03`), `2B-hi` (`110K`, `β=0.10`), `2C` (`500K` flow prior) |
| `run1_xl` | `R1XL` | `SiT-XL/2` | **`0 → 100K`** | Same `No-L_sem + SC` design on `XL/2` (`depth=28, hidden=1152, heads=16, encoder_depth=8`) | `2A`, `2B` (`105K/110K/115K`, `β=0.03`), `2B-hi` (`110K`, `β=0.10`), `2C` |
| `run2_full_sc_b` | `R2B` | `SiT-B/2` | **`0 → 100K`** | Control: exact `CoREG-Full` (`L_img + 0.03*L_sem + 0.5*L_REPA`) **+ per-sample `SC`** (`L_sem` flows into DINO) | None (already has trained `head_c`) |
| `run3_norepa_b` | `R3B` | `SiT-B/2` | **`0 → 100K`** | Same as `run1_b` from scratch **EXCEPT `L_REPA → DINO == 0.000`** (both direct & indirect blocked in **1 single `backward()`**) | `2A`, `2B` (`105K/110K/115K`, `β=0.03`), `2B-hi` (`110K`, `β=0.10`), `2C` |

### Why Stage 2 Has 4 Variants (No Re-running Stage 1!)
- **Stage 2A (`100K → 105K`, head-only):** Freezes ALL of DINO and non-head SiT (`y_embedder.train()` preserved for exact 10% CFG dropout). Trains only `final_linear_cls` (`590,592` params). Tracks `raw`, `EMA(0.999)` (**default for eval**), `EMA(0.9999)`.
- **Stage 2B (`100K → 115K`, continuous):** Freezes ALL DINO (`0.0` checksum diff asserted). **Transfers Stage 1 `SiT` AdamW state** (avoids cold-Adam shock seen in `P17-Toy`). Single continuous run saving **`105K` (`+5K`), `110K` (`+10K`), `115K` (`+15K`)**, logging `val_vloss_sem_norm` every `1K` steps.
- **Stage 2B-hi (`100K → 110K`, `β=0.10`):** Same as Stage 2B with `β=0.10` (safe because DINO is 100% frozen; converges `v_c` ~2–3× faster).
- **Stage 2C (Standalone 10M `c0 | y` Flow Prior):** Extracts `500K` `(c0, y)` `fp16` pairs from Stage 1 `100K` frozen DINO + `SC`, trains 6-block AdaLN-ResMLP (`hidden=1024`, `30K` steps, `bs=1024`, `EMA=0.999`, `< 90s`), samples `c0_gen_10k.pt` and `c0_gen_50k.pt` (`50` Euler steps), and feeds `c_t = (1 - t_c) c0_gen + t_c eps_c` into Stage 1 `100K` EMA SiT (`0% L_sem` in both DINO and SiT!).

---

## 2. True Computation-Path Optimizations (Verified by `test_fast_paths_cpu.py`)

We **NEVER** multiply an unused loss term by `0`. Disabled computation paths are physically skipped:

| Phase / Run | What Is Physically Skipped | Mechanism |
|---|---|---|
| Warmup `0→5K` (`R1B`, `R1XL`, `R2B`, `R3B`) | `vreg_tail` fwd + bwd + AdamW state | `mu_f = h_cls_f.detach()` directly from frozen `repa_tail`; `vreg_tail` AdamW entries `== 0`, diff `== 0.0` asserted at step `5,000` |
| Stage 1 (`R1B`, `R1XL`, `R3B`) | `final_linear_cls`, `eps_c - c0`, `L_sem`, `norm_final`/`modulate` on CLS token | `FastREGSiT.forward(..., compute_v_cls=False)` slices `h[:, 1:]` BEFORE `final_layer.norm_final`; `head_c` checksum `== 0.0` asserted |
| All runs (`FastAdaptiveDINOTail`) | `log_sigma_head`, variational noise, `tau * log_sigma`, double-backward | `log_sigma_head` kept frozen in `state_dict` solely for `strict=True` parity with `P17v2` / `P2.2`, **never invoked in `forward()`** |
| Run 3 post-warmup (`1` single `backward()`) | Main pass skips `projectors[0]` & `final_linear_cls`; REPA pass skips `blocks[k:]`, `final_layer`, `unpatchify`, `final_linear_cls` | Shared `cond = embed_cond(t, y)` (identical CFG dropout mask!); `forward_repa_only(x_t, t, y, c_t.detach(), cond)` runs ONLY blocks `0..3` (`33%` of `B/2`) -> strictly `0.000` REPA grad leak to DINO |
| Stage 2A (`head_c` only) | `projectors[0]`, `final_layer.linear`, `unpatchify`, norm/modulate on 256 image tokens, trunk autograd | `forward_cls_only(...)` runs trunk under `torch.no_grad()`, slices `h[:, 0:1]` before `norm_final`, applies grad ONLY to `final_linear_cls` (`v_img` diff `== 0.0` asserted) |
| Eval with `--c0-override` (`Oracle` & `Stage 2C`) | `final_linear_cls` | `make_guided_vel_fn(..., compute_v_cls=False)` |
| **System-level DDP + Compile Speedups** | Post-bwd comm stall, 9× per-microbatch `.item()` syncs, duplicate `x_embedder` in Run 3, uncompiled Stage 2A trunk | Bucketed `DDP(gradient_as_bucket_view=True)` + `bf16_compress_hook` + `no_sync()` on grad-accum; GPU tensor accumulators synced only every `log_every=50` steps; raised 80 GB `micro_bs` defaults (`B:256, L:96, XL:64`, auto OOM backoff); shared `x_tok` + `cond` inside `Run3CombinedWrapper`; compiled `ClsTrunkWrapper` + skipped `F.normalize(h_patch)` in Stage 2A |

---

## 3. Unified Evaluation Suite (`jobs_20261223.py` & `eval_unified.py`)

Every run & Stage 2 variant is evaluated with the **exact same offline pipeline** (per-index seeds `NOISE_SEED=1_234_567`, `CLS_NOISE_SEED=2_234_567`, `y = idx % 1000`, `SD-VAE-ft-ema` fp16 decode, `adm_cached.py` unmodified ADM evaluator):

1. **`α`-Sweep (`α ∈ {1, 2, 4, 8}`, `FID-10K`):** `Euler 2/3/4/5`, `UniPC-2 5`, and **`SDE-250`**.
2. **Official `FID-50K` on `SDE-250`:** at `α = 1` AND dynamic **`best α`** (auto-picked from completed `FID-10K` CSV; skipped automatically if `best α == 1` to avoid duplicate 50K compute).
3. **`CFG_c` vs `class-CFG` (`w ∈ {1.5, 2.0, 3.0}`):** at `Euler-5` & `UniPC-2 5` (`α = 1, 8`) + `SDE-250` (`α = 1`). Logs `FID, sFID, IS, Precision, Recall`, and **`CLIP Vendi` / `CLIP pairdist`** (`vit_base_patch16_clip_224.openai`).
   - Exact **`CFG_c`**: keeps `y` identical, contrasts `c_t` vs `eps_c` for `v_x`, keeps `v_c` strictly unguided (`c_t` branch).
4. **`gt_corrupted` Oracle (`Euler-5` & `Euler-250`, `α = 1, 8`):** on Stage 1 `100K` checkpoints (`R1B`, `R1XL`, `R3B`). Separates representation quality (Stage 1) from `v_c` head fit (Stage 2A / 2B-105K/110K/115K / 2B-hi / 2C).
5. **Representation Anatomy + Eigenbands + Cross-`Ridge R²`:**
   - Dense `mEf` logging during training at `0, 5K, 6K, 7K, 8K, 9K, 10K, 12.5K, 15K, 25K, 50K, 75K, 100K`.
   - Float64 `Σ_B / Σ_W / Σ_tot` spectra (`λ₁(Σ_W)`, `eR_PR`, `eR_ent`, `WC%`, `RMS`, `cRMS`, `mEf`, `cos_to_frozen`, Gaussian Euler retention).
   - `Color / Layout / Texture / VAE 4×4 / App / Class` probes (both `raw` and `within-class`).
   - **Eigenband probes:** `top 1–16`, `mid 17–64`, `extra 65–128`, `tail 129–768` in `Σ_W` basis.
   - **Directional Cross-`Ridge R²`:** `R1B ↔ R3B ↔ CoREG-Full 100K (+ R2B + Frozen)` incl. residual probes & eigenband transfer.

---

## 4. Exact Offline Setup & Asset Rules

### 4.1 Sharing `$ROOT` with `2026-12-20_siglip2_sitl`
Set `export ROOT=/path/to/existing_root`. All heavy read-only files (`in1k_wds`, `hf`, `repos`, `adm`, `eval_assets`, `refs`, `venv`, `venv_adm`, `adm_cache`) are reused **zero-copy**! Outputs for this campaign are strictly isolated in:
- `WORK=$ROOT/work_20261223`
- `OUT=$ROOT/out_20261223`

### 4.2 Fetching Assets (on a networked machine)
```bash
python3 -m pip install 'huggingface_hub>=0.27,<1'
python3 fetch_assets.py "$ROOT"
```
**Optional `P17v2` `50K` resume for `run1_b`:**
By default, `run1_b` trains **from scratch `0 → 100K`** (zero dependency on `P17v2`). If you ever want to resume from `P17v2`'s `50K` checkpoint instead once it finishes on HF:
```bash
python3 fetch_assets.py "$ROOT" --only p17v2
RESUME_P17=1 ROOT="$ROOT" bash run.sh run1_b
```

### 4.3 Optional Held-Out Validation Override for Oracle
`prepare_caches.py` automatically creates 100%-offline `in1k_bal_5k.pt` and `oracle_bal_10k.pt` from `$DATA_DIR` (`in1k_wds`). If you have a held-out ImageNet-1K val subset formatted as `{"rgb224_u8": uint8[10000,3,224,224], "y": int64[10000]}` ordered `y = idx % 1000`, drop it at `$ROOT/eval_assets/in1k_val_10k_bal.pt` and `eval_unified.py oracle-prep` will prefer it automatically.

---

## 5. Recommended Execution Order & Estimated Compute

| Step | Command | Recommended GPUs | Notes / Expected Wall-Time (H100 80GB) |
|---|---|---|---|
| **0. Setup** | `ROOT=$ROOT bash run.sh setup` | CPU | ~2–3 min if venvs missing; 0s if reused from `2026-12-20` |
| **1. CPU Audit** | `ROOT=$ROOT bash run.sh selftest` | CPU | `< 15s` — must print `ALL 11 FAST-PATH TESTS PASSED` |
| **2. Smoke Test** | `ROOT=$ROOT bash run.sh run3_norepa_b test` | 1 GPU | ~3–5 min (20 steps + Stage 2 + tiny eval + REPORT.md) |
| **3. Run 2** | `ROOT=$ROOT bash run.sh run2_full_sc_b` | 1–4 GPUs | **Watch `mEf` densely at `5K–15K`!** Stop early only if instructed (use `COLLAPSE_ALERT` log) |
| **4. Run 3** | `ROOT=$ROOT bash run.sh run3_norepa_b` | 2–4 GPUs | `0→100K` (~1.15× Run 1 step time due to 4-block REPA pass) + Stage 2 + eval |
| **5. Run 1** | `ROOT=$ROOT bash run.sh run1_b` | 1–4 GPUs | `0→100K` from scratch (baseline `No-L_sem + SC`, fastest 1-fwd/1-bwd path) + Stage 2 + eval |
| **6. Run 1-XL** | `ROOT=$ROOT bash run.sh run1_xl` | 4–8 GPUs | `0→100K` on `SiT-XL/2` (~4–5× `B/2` step time; auto microbatch `32` on 80GB) |

### Slurm Example
```bash
sbatch --gres=gpu:4 --cpus-per-task=32 --wrap "ROOT=$ROOT bash run.sh run3_norepa_b"
sbatch --gres=gpu:4 --cpus-per-task=32 --wrap "ROOT=$ROOT bash run.sh run2_full_sc_b"
sbatch --gres=gpu:4 --cpus-per-task=32 --wrap "ROOT=$ROOT bash run.sh run1_b"
sbatch --gres=gpu:8 --cpus-per-task=64 --wrap "ROOT=$ROOT bash run.sh run1_xl"
```

### Split Training & Evaluation (If Desired)
```bash
ROOT=$ROOT bash run.sh run1_b train     # Stage 1 only
ROOT=$ROOT bash run.sh run1_b stage2    # Stage 2A + 2B + 2B-hi + 2C
ROOT=$ROOT bash run.sh run1_b eval      # Parallel O_EXCL eval queue (safe to run alongside training!)
```

**Crash / Timeout Recovery:** Resubmit the **exact same command**. Training resumes automatically from `checkpoints/latest.pt` (saved every `2,500` steps) even if the GPU count changes. Eval skips all completed `.done` jobs and CSV rows automatically.

---

## 6. Watchpoints & Health Checks

1. **Run 2 (`CoREG-Full-SC`) `mEf` Collapse Watch:** Check `$OUT/REPORT.md` Section 1 or `$WORK/run2_coreg_full_sc_b/stage1/diag.jsonl` around steps `5K, 6K, 7K, 8K, 9K, 10K, 12.5K, 15K`. On Toy, `CoREG-Full+SC` collapsed to `mEf → 0.90`. The trainer logs `[COLLAPSE_ALERT mEf>0.50!]` automatically (**does NOT abort** unless `--stop-on-collapse` is passed). **Do NOT delete collapse checkpoints** — they are valuable scientific evidence!
2. **Warmup Audit (`step == 5,000`):** Trainer hard-asserts `vreg_tail diff == 0.0` and `AdamW entries == 0`.
3. **Stage 2A Audit:** Trainer hard-asserts `non_head_sit diff == 0.0`, `DINO diff == 0.0`, and fixed-batch `v_img diff == 0.0`.
4. **Stage 2B Audit:** Trainer hard-asserts `DINO diff == 0.0` and logs `transferred_sit_group(...)` showing Stage 1 AdamW state was restored.
5. **Eval Failures:** Run `ROOT=$ROOT bash run.sh status` to check `failed=N`. Inspect `$OUT/jobs/<job_id>.log`. After fixing, run `python3 jobs_20261223.py retry` and resubmit `bash run.sh <exp> eval`.

---

## 7. Exact Deliverables to Send Back

1. **`$OUT/REPORT.md`** (can be sent mid-run too!)
2. **`$OUT/fid/*.csv`** (`R1B.csv`, `R1XL.csv`, `R2B.csv`, `R3B.csv`)
3. **`$OUT/anatomy/*.json`** (all anatomy/eigenband JSONs + `cross_ridge_r1_r3_full.json`)
4. **`$WORK/*/stage*/diag.jsonl`** & **`$WORK/*/stage*/train_log.csv`** (dense `mEf` & Stage 2 `val_vloss_sem_norm` curves)
5. **Keep `$WORK/*/stage*/checkpoints/`** until both sides finish reading the results.
