#!/usr/bin/env bash
# Single entrypoint for the 2026-12-23 No-L_sem + SC 100K campaign (100% offline during train/eval).
#
#   ROOT=/path/to/data bash run.sh setup                      # once: create offline venvs (reuses existing if present)
#   ROOT=/path/to/data bash run.sh selftest                   # CPU unit tests verifying zero-waste fast paths
#   ROOT=/path/to/data bash run.sh run1_b [all|train|stage2|eval|test]
#   ROOT=/path/to/data bash run.sh run1_xl [all|train|stage2|eval|test]
#   ROOT=/path/to/data bash run.sh run2_full_sc_b [all|train|eval|test]
#   ROOT=/path/to/data bash run.sh run3_norepa_b [all|train|stage2|eval|test]
#   ROOT=/path/to/data bash run.sh status | report
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source ./env.sh
trap 'trap - TERM INT; kill 0' TERM INT
die() { echo "ERROR: $*" >&2; exit 1; }
usage() { sed -n '2,10p' run.sh; exit 1; }

if [[ "${1:-}" == setup ]]; then
  set -e
  PY311="${PY311:-python3.11}"
  command -v "$PY311" >/dev/null || die "Python 3.11 not found; set PY311=/path/to/python3.11"
  if [[ ! -f "$ROOT/venv/.ok" ]]; then
    rm -rf "$ROOT/venv"; "$PY311" -m venv "$ROOT/venv"
    "$ROOT/venv/bin/python" -m pip install -q --no-index --find-links "$ROOT/wheels/train" -r <(grep -v '^--' requirements-train.txt)
    touch "$ROOT/venv/.ok"
  fi
  if [[ ! -f "$ROOT/venv_adm/.ok" ]]; then
    rm -rf "$ROOT/venv_adm"; "$PY311" -m venv "$ROOT/venv_adm"
    "$ROOT/venv_adm/bin/python" -m pip install -q --no-index --find-links "$ROOT/wheels/adm" -r requirements-adm.txt
    touch "$ROOT/venv_adm/.ok"
  fi
  echo "SETUP DONE (ROOT=$ROOT)."
  exit 0
fi

command -v "$PYBIN" >/dev/null || die "No venv at $PYBIN: run 'ROOT=$ROOT bash run.sh setup'"
mkdir -p "$OUT/logs" "$OUT/train_state" "$OUT/jobs" "$WORK"

if [[ "${1:-}" == selftest ]]; then exec "$PYBIN" test_fast_paths_cpu.py; fi
if [[ "${1:-}" == status ]]; then exec "$PYBIN" jobs_20261223.py status; fi
if [[ "${1:-}" == report ]]; then "$PYBIN" report_20261223.py && echo "$OUT/REPORT.md"; exit 0; fi

EXP="${1:-}"; WHAT="${2:-all}"
[[ "$WHAT" =~ ^(all|train|stage2|eval|test)$ ]] || usage

case "$EXP" in
  run1_b)         KEY=R1B  NAME=run1_nolsem_sc_b    ARCH=B  S1_MODE=stage1_nolsem_sc            HAS_S2=1 INIT_P17=1 ;;
  run1_xl)        KEY=R1XL NAME=run1_nolsem_sc_xl   ARCH=XL S1_MODE=stage1_nolsem_sc            HAS_S2=1 INIT_P17=0 ;;
  run2_full_sc_b) KEY=R2B  NAME=run2_coreg_full_sc_b ARCH=B S1_MODE=coreg_full_sc               HAS_S2=0 INIT_P17=0 ;;
  run3_norepa_b)  KEY=R3B  NAME=run3_norepa_dino_b  ARCH=B  S1_MODE=stage1_nolsem_sc_norepa_dino HAS_S2=1 INIT_P17=0 ;;
  *) usage ;;
esac

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  GPU_LIST="$CUDA_VISIBLE_DEVICES"
else
  GPU_LIST=$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd, -)
fi
IFS=, read -ra GPUS <<< "$GPU_LIST"; NG=${#GPUS[@]}
(( NG > 0 )) || die "No GPU visible"
NT=1; while (( NT * 2 <= NG && NT * 2 <= ${MAX_TRAIN_GPUS:-8} )); do NT=$((NT * 2)); done
TRAIN_GPUS=$(IFS=,; echo "${GPUS[*]:0:NT}")
LOG="$OUT/logs/${EXP}"

if [[ "$WHAT" == test ]]; then
  export COREG_TEST=1
  STOP_S1=20; STOP_2A=40; STOP_2B=40; STOP_2B_HI=40; SAVE_2B=40; EXTRA_FLAG="--smoke --no-compile"
else
  STOP_S1=100000; STOP_2A=105000; STOP_2B=115000; STOP_2B_HI=110000; SAVE_2B="105000,110000,115000"; EXTRA_FLAG=""
fi

launch_train() {
  local mode="$1" rdir="$2" stop="$3" init_from="$4" save_steps="$5" beta="$6" diag_every="$7"
  local init_arg=()
  [[ -n "$init_from" ]] && init_arg=(--init-from "$init_from")
  if (( NT > 1 )); then
    CUDA_VISIBLE_DEVICES="$TRAIN_GPUS" "$PYBIN" -m torch.distributed.run --standalone --nproc_per_node="$NT" \
      train_fast_sc.py --mode "$mode" --arch "$ARCH" --run-name "$NAME" --run-dir "$rdir" \
      --data-dir "$DATA_DIR" --eval-dir "$EVAL_DIR" --repa-dir "$REPA_DIR" --state-dir "$OUT/train_state" \
      --stop-step "$stop" --save-steps "$save_steps" --beta "$beta" --diag-every "$diag_every" \
      "${init_arg[@]}" $EXTRA_FLAG
  else
    CUDA_VISIBLE_DEVICES="$TRAIN_GPUS" "$PYBIN" \
      train_fast_sc.py --mode "$mode" --arch "$ARCH" --run-name "$NAME" --run-dir "$rdir" \
      --data-dir "$DATA_DIR" --eval-dir "$EVAL_DIR" --repa-dir "$REPA_DIR" --state-dir "$OUT/train_state" \
      --stop-step "$stop" --save-steps "$save_steps" --beta "$beta" --diag-every "$diag_every" \
      "${init_arg[@]}" $EXTRA_FLAG
  fi
}

prepare_caches() {
  CUDA_VISIBLE_DEVICES="${GPUS[0]}" "$PYBIN" prepare_caches.py "$EVAL_DIR" --data-dir "$DATA_DIR" > "$LOG.cache.log" 2>&1 || die "prepare_caches failed; see $LOG.cache.log"
}

run_stage1() {
  local init_p=""
  if (( INIT_P17 == 1 )) && [[ "$WHAT" != test ]]; then
    if [[ -f "$REF_DIR/p17v2_stage1_0050000.pt" ]]; then
      init_p="$REF_DIR/p17v2_stage1_0050000.pt"
    elif [[ "${ALLOW_SCRATCH:-0}" == "1" ]]; then
      echo "[$EXP] ALLOW_SCRATCH=1: starting fresh 0->100K without P17v2 50K ckpt."
    else
      die "Missing $REF_DIR/p17v2_stage1_0050000.pt. Run 'python3 fetch_assets.py $ROOT --only p17v2' once P17v2 finishes 50K, or set ALLOW_SCRATCH=1."
    fi
  fi
  echo "[$EXP] Stage 1 ($S1_MODE, arch=$ARCH) on GPUs $TRAIN_GPUS -> $WORK/$NAME/stage1"
  launch_train "$S1_MODE" "$WORK/$NAME/stage1" "$STOP_S1" "$init_p" "25000,50000,75000,100000" "0.03" "0" || die "Stage 1 failed"
}

run_stage2() {
  (( HAS_S2 == 1 )) || return 0
  local s1_ck="$WORK/$NAME/stage1/checkpoints/$(printf '%07d' "$STOP_S1").pt"
  [[ -f "$s1_ck" ]] || die "Stage 1 checkpoint missing: $s1_ck"
  echo "[$EXP] Stage 2A (head-only fast path)"
  launch_train stage2a "$WORK/$NAME/stage2a" "$STOP_2A" "$s1_ck" "$STOP_2A" "0.03" "1000" || die "Stage 2A failed"
  echo "[$EXP] Stage 2B (freeze DINO + full SiT, beta=0.03, saving $SAVE_2B)"
  launch_train stage2b "$WORK/$NAME/stage2b" "$STOP_2B" "$s1_ck" "$SAVE_2B" "0.03" "1000" || die "Stage 2B failed"
  echo "[$EXP] Stage 2B-hi (freeze DINO + full SiT, beta=0.10 fast branch)"
  launch_train stage2b "$WORK/$NAME/stage2b_hi" "$STOP_2B_HI" "$s1_ck" "$STOP_2B_HI" "0.10" "1000" || die "Stage 2B-hi failed"
  echo "[$EXP] Stage 2C (standalone 10M c0|y flow prior)"
  local s2c_extra=("--gen-50k")
  [[ "$WHAT" == test ]] && s2c_extra=("--smoke" "--no-compile")
  CUDA_VISIBLE_DEVICES="${GPUS[0]}" "$PYBIN" stage2c_prior.py \
    --stage1-ckpt "$s1_ck" --data-dir "$DATA_DIR" --out-dir "$WORK/$NAME/stage2c" "${s2c_extra[@]}" || die "Stage 2C failed"
}

run_eval_workers() {
  local pids=()
  for g in "${GPUS[@]}"; do
    "$PYBIN" jobs_20261223.py worker --gpu "$g" --run "$KEY" > "$LOG.eval_g${g}.log" 2>&1 &
    pids+=($!)
  done
  local fail=0
  for p in "${pids[@]}"; do wait "$p" || fail=1; done
  "$PYBIN" report_20261223.py
  return "$fail"
}

if [[ "$WHAT" == eval ]]; then
  prepare_caches
  run_eval_workers
  exit $?
fi

prepare_caches
if [[ "$WHAT" == stage2 ]]; then
  run_stage2
  exit 0
fi
run_stage1
if [[ "$WHAT" == train ]]; then
  exit 0
fi
run_stage2
run_eval_workers
