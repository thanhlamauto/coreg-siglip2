#!/usr/bin/env bash
# REVO Pure Unified U4C-PF (2x2 tokens, 4 x 192 = 768 numbers), SiT-B/2, 0 -> 100K, scored at 50K and 100K. Same recipe and same $ROOT as 2026-12-30_u1pf_v2_400k.
#   ROOT=/data bash run.sh setup    venv, ImageNet latents, models, FID assets (needs internet; skips what exists)
#   ROOT=/data bash run.sh test     unit tests, then on a GPU machine 60 real steps with a restart and 3 tiny FID cells. Ends with TEST_OK
#   ROOT=/data bash run.sh all      train and score each milestone; the same command resumes after any stop
#   ROOT=/data bash run.sh train | eval STEP | report | pack
# LOCAL_ONLY=1: no W&B, no upload. `pack` (also run at the end of `all`) puts tables and logs, no checkpoints, in one small file.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
die() { echo "ERROR: $*" >&2; exit 1; }
WHAT="${1:-all}"; [[ "$WHAT" =~ ^(setup|test|all|train|eval|report|pack)$ ]] || { sed -n '2,7p' run.sh; exit 1; }
RUN=u4c_pf_b_100k
export ROOT="${ROOT:-$PWD/workdir}"; export WORK="${WORK:-$ROOT/work_$RUN}" OUT="${OUT:-$ROOT/out_$RUN}"; mkdir -p "$ROOT"
source ./env.sh
if [[ "$WHAT" == setup ]]; then
  command -v uv >/dev/null || die "install uv first: https://docs.astral.sh/uv/"
  unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE DIFFUSERS_OFFLINE; export ADM_BACKEND=torch
  req=requirements-train.txt; [[ "$TORCH_CUDA" == cu128 ]] && req=requirements-train-cu128.txt
  [[ -x "$ROOT/venv/bin/python" ]] || uv venv --python 3.11 "$ROOT/venv" || die "venv"
  uv pip install --python "$ROOT/venv/bin/python" --index-strategy unsafe-best-match -r "$req" || die "pip install"
  "$ROOT/venv/bin/python" fetch_assets.py "$ROOT" --only repos,models,eval,adm,data || die "fetch_assets"
  echo SETUP_OK; exit 0
fi
pack() {
  local f="$OUT/${RUN}_results.tar.gz" l=() p
  while IFS= read -r p; do l+=("${p#"$ROOT"/}"); done < <(find "$WORK" "$OUT" -type f \( -name '*.csv' -o -name '*.json' -o -name '*.jsonl' -o -name '*.md' -o -name '*.log' -o -name 'pca_2x2_192.pt' \) -not -path '*/_test/*')
  (( ${#l[@]} )) || die "nothing to pack yet"
  tar czf "$f.tmp" -C "$ROOT" "${l[@]}" && mv "$f.tmp" "$f" && echo "PACK_OK $f ($(du -h "$f" | cut -f1))"
}
[[ "$WHAT" == pack ]] && { pack; exit; }
trap 'trap - TERM INT; kill 0' TERM INT
[[ -x "$PYBIN" ]] || die "no venv at $PYBIN: run 'ROOT=$ROOT bash run.sh setup'"
if [[ "$WHAT" == test ]]; then export COREG_TEST=1 WORK="$WORK/_test" OUT="$OUT/_test"; rm -rf "$WORK" "$OUT"; fi   # never touches the real run
D="$WORK/$RUN"; O="$OUT/$RUN"; mkdir -p "$D" "$O" "$OUT"/{logs,jobs,train_state}
[[ "$WHAT" == report ]] && exec "$PYBIN" report.py
if [[ "$WHAT" == test ]]; then
  "$PYBIN" test_unit.py || die "unit tests"
  "$PYBIN" -c 'import sys, torch; sys.exit(not torch.cuda.is_available())' || { echo "no GPU: the 60 training steps were skipped"; echo TEST_OK; exit 0; }
fi
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then IFS=, read -ra GPUS <<< "$CUDA_VISIBLE_DEVICES"; else mapfile -t GPUS < <(nvidia-smi --query-gpu=index --format=csv,noheader); fi
NG=${#GPUS[@]}; (( NG > 0 )) || die "no GPU"; NT=1; while (( NT * 2 <= NG && NT < 8 )); do NT=$((NT * 2)); done
export EVAL_SHARDS=$NG; TG=$(IFS=,; echo "${GPUS[*]:0:NT}")
if [[ "${ENABLE_WANDB:-0}" == 1 && "$WHAT" =~ ^(all|train)$ ]]; then  # the trainer only warns, so a 400K run could finish with no log
  [[ -n "${WANDB_PROJECT:-}" ]] || die "ENABLE_WANDB=1 needs WANDB_PROJECT"
  "$PYBIN" -c 'import sys, wandb; sys.exit(0 if wandb.api.api_key else "no W&B key: run wandb login")' || die "W&B is not usable"
fi
launch=("$PYBIN"); (( NT > 1 )) && launch=("$PYBIN" -m torch.distributed.run --standalone --nproc_per_node="$NT")
if (( NT > 1 )) && [[ "$WHAT" != eval ]]; then
  CUDA_VISIBLE_DEVICES="$TG" timeout -k 5 90 "${launch[@]}" nccl_check.py > "$OUT/logs/nccl.log" 2>&1 || die "NCCL hung or failed ($OUT/logs/nccl.log): set NCCL_SO to the libnccl.so.2 of nvidia-nccl-cu12 2.27.5"
fi
CUDA_VISIBLE_DEVICES="${GPUS[0]}" "$PYBIN" prepare_caches.py "$EVAL_DIR" --data-dir "$DATA_DIR" > "$OUT/logs/cache.log" 2>&1 || die "prepare_caches ($OUT/logs/cache.log)"

if [[ "$WHAT" == test ]]; then SCHED=(--warmup-steps 10 --dino-freeze-step 30 --cls-ramp-steps 10 --prior-ramp-steps 10 --lam-prior-frozen-ramp 10 --pf-ramp 10 --save-steps 30,60 --ckpt-every 30 --diag-every 30 --log-every 1 --skip-init-diag --smoke); MS=(30 60)
else SCHED=(--warmup-steps 5000 --dino-freeze-step 50000 --cls-ramp-steps 5000 --prior-ramp-steps 1000 --lam-prior-frozen-ramp 5000 --pf-ramp 5000 --save-steps 50000,100000 --ckpt-every 2500 --diag-every 5000); MS=(50000 100000); fi
ck() { printf '%s/checkpoints/%07d.pt' "$D" "$1"; }
train_to() {  # resumes from checkpoints/latest.pt
  [[ -s "$(ck "$1")" ]] && return 0
  local wb=(); [[ "${ENABLE_WANDB:-0}" == 1 && "$WHAT" != test ]] && wb=(--wandb-project "${WANDB_PROJECT:?set WANDB_PROJECT}" --wandb-entity "${WANDB_ENTITY:-}" --wandb-run-name "$RUN" --wandb-id "${RUN//_/-}-s0")
  echo "$(date +%T) TRAIN to $1 on GPUs $TG"
  CUDA_VISIBLE_DEVICES="$TG" "${launch[@]}" train_u4c.py --arch B --unified --run-name "$RUN" --run-dir "$D" --data-dir "$DATA_DIR" --eval-dir "$EVAL_DIR" --repa-dir "$REPA_DIR" --state-dir "$OUT/train_state" --pca-path "$WORK/pca_2x2_192.pt" \
    --global-bs 256 --seed 0 --lr-sit 1e-4 --lr-dino 2e-5 --lr-prior 3e-4 --wd-prior 1e-4 --ema-decay 0.9999 --ema-prior 0.999 --lam-repa 0.5 --p-drop-c 0.0 --prior-k-times 4 --async-cls-mode clean_ramp \
    --lam-prior 0.05 --lam-prior-frozen 0.20 --pf-prob 0.5 --pf-smin 0.05 --pf-smax 0.30 "${SCHED[@]}" --stop-step "$1" ${wb[@]+"${wb[@]}"} >> "$OUT/logs/train.log" 2>&1
  [[ -s "$(ck "$1")" ]]
}
score() {
  local s=$1 C; C="$(ck "$s")"; local c0="$O/c0_$s" L="$OUT/logs/eval_$s" n=10000 p=() r=0 g; [[ -s "$C" ]] || die "no checkpoint $C"; mkdir -p "$c0"; [[ -e "$O/eval_$s.done" ]] && return 0
  echo "$(date +%T) EVAL $s"; export EVAL_STEP=$s; local w; [[ "$WHAT" == test ]] && n=64
  read -ra w <<< "$("$PYBIN" -c 'import os, jobs; print(*jobs.CLS_FILES[int(os.environ["EVAL_STEP"])])')"; (( ${#w[@]} )) || return 1
  local one="${GPUS[0]}"
  [[ -s "$c0/real.pt" ]] || CUDA_VISIBLE_DEVICES=$one "$PYBIN" eval_unified.py oracle-prep --checkpoint "$C" --eval-dir "$EVAL_DIR" --out "$c0/real.pt" > "$L.c0.log" 2>&1 || return 1
  CUDA_VISIBLE_DEVICES=$one "$PYBIN" prior_eval.py sample "$C" "$c0" $n "${w[@]}" >> "$L.c0.log" 2>&1 || return 1
  if [[ "$WHAT" == test ]] || (( s >= 100000 )); then grep -qs "\"step\": $s," "$O/val_t.jsonl" || CUDA_VISIBLE_DEVICES=$one "$PYBIN" prior_eval.py valloss "$C" "$O/val_t.jsonl" >> "$L.c0.log" 2>&1 || return 1; fi
  rm -f "$OUT"/jobs/*.lock "$OUT"/jobs/*.fail   # left behind by a killed run
  for g in "${GPUS[@]}"; do "$PYBIN" jobs.py worker --gpu "$g" --run U4C > "$L.g$g.log" 2>&1 & p+=($!); done; for g in "${p[@]}"; do wait "$g" || r=1; done; (( r == 0 )) || return 1
  if [[ "$WHAT" == test ]] || (( s == 100000 )); then grep -qs "\"step\": $s," "$O/latency.jsonl" || CUDA_VISIBLE_DEVICES=$one "$PYBIN" prior_eval.py latency "$C" "$O/latency.jsonl" >> "$L.c0.log" 2>&1 || return 1; fi
  touch "$O/eval_$s.done"; "$PYBIN" report.py > /dev/null; echo "$(date +%T) EVAL_OK $s"
}
if [[ "$WHAT" == test ]]; then
  for s in "${MS[@]}"; do train_to "$s" || { tail -n 30 "$OUT/logs/train.log"; die "training"; }; done
  "$PYBIN" check_test_run.py "$D" || die "log check"
  score 60 || { tail -n 20 "$OUT"/logs/eval_60.*; die "scoring"; }; "$PYBIN" report.py; echo TEST_OK; exit 0
fi
if [[ "$WHAT" == eval ]]; then score "${2:?STEP}" || die "scoring failed; see $OUT/logs/eval_$2.*"; exit 0; fi
for s in "${MS[@]}"; do
  n=0; until train_to "$s"; do n=$((n + 1)); (( n < 3 )) || die "training failed 3 times; see $OUT/logs/train.log"; sleep 10; done; echo "$(date +%T) TRAIN_OK $s"
  [[ "$WHAT" == train ]] || score "$s" || { echo "WARNING: scoring $s failed; training goes on, rerun: bash run.sh eval $s"; FAILED=1; }
done
[[ -z "${FAILED:-}" ]] || die "some milestones are not scored"; pack; echo "$(date +%T) ALL_DONE"
