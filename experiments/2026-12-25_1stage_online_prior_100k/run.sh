#!/usr/bin/env bash
# Single entrypoint for the 2026-12-25 1-Stage Decoupled Co-Evolution campaign (Option 1 + 13.53M Online Prior).
# ZERO Stage 2 post-hoc wait! Reuses read-only $ROOT assets from 2026-12-23/2026-12-20.
#
#   ROOT=/path/to/data bash run.sh setup
#   ROOT=/path/to/data bash run.sh selftest
#   ROOT=/path/to/data bash run.sh online_13m_b [all|train|eval|test]
#   ROOT=/path/to/data bash run.sh online_13m_xl [all|train|eval|test]
#   ROOT=/path/to/data bash run.sh coprior_30m_b_400k [all|train|eval|test]
#   ROOT=/path/to/data bash run.sh revo_30m_b_200k [all|train|eval|test]
#   ROOT=/path/to/data bash run.sh revo_30m_xl_400k [all|train|eval|test]
#   ROOT=/path/to/data bash run.sh status | report
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source ./env.sh
trap 'trap - TERM INT; kill 0' TERM INT
die() { echo "ERROR: $*" >&2; exit 1; }
usage() { sed -n '2,9p' run.sh; exit 1; }

if [[ "${1:-}" == setup ]]; then
  set -e
  PY311="${PY311:-python3.11}"
  command -v "$PY311" >/dev/null || die "Python 3.11 not found; set PY311=/path/to/python3.11"
  if [[ ! -f "$ROOT/venv/.ok" ]]; then
    rm -rf "$ROOT/venv"; "$PY311" -m venv "$ROOT/venv"
    tr=train; [[ "$TORCH_CUDA" == cu128 ]] && tr=train_cu128
    "$ROOT/venv/bin/python" -m pip install -q --no-index --find-links "$ROOT/wheels/$tr" -r <(grep -v '^--' "requirements-${tr//_/-}.txt")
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

if [[ "${1:-}" == selftest ]]; then exec "$PYBIN" test_1stage_cpu.py; fi
if [[ "${1:-}" == status ]]; then exec "$PYBIN" jobs_20261225.py status; fi
if [[ "${1:-}" == report ]]; then "$PYBIN" report_20261225.py && echo "$OUT/REPORT.md"; exit 0; fi

EXP="${1:-}"; WHAT="${2:-all}"
[[ "$WHAT" =~ ^(all|train|eval|test)$ ]] || usage

case "$EXP" in
  online_13m_b)       KEY=O1B           NAME=online_13m_b       ARCH=B  ;;
  online_13m_xl)      KEY=O1XL          NAME=online_13m_xl      ARCH=XL ;;
  coprior_30m_b_400k) KEY=COPRIOR_B400K NAME=coprior_30m_b_400k ARCH=B  ;;
  revo_30m_b_200k)    KEY=REVO_B200K    NAME=revo_30m_b_200k    ARCH=B  ;;
  revo_30m_xl_400k)   KEY=REVO_XL400K   NAME=revo_30m_xl_400k   ARCH=XL ;;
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
if [[ "$WHAT" == test ]]; then  # never share .done files, 64-sample priors or CSV rows with the real run
  export WORK="$WORK/_test" OUT="$OUT/_test"
  rm -rf "$WORK/$NAME" "$OUT"
  export WANDB_RUN_NAME="${WANDB_RUN_NAME:-$NAME}_test" WANDB_ID=""  # exercise W&B without touching the real run
  mkdir -p "$OUT/logs" "$OUT/train_state" "$OUT/jobs" "$WORK"
fi
LOG="$OUT/logs/${EXP}"
if [[ "${ENABLE_WANDB:-0}" == 1 && "$WHAT" != eval ]]; then  # the trainer only warns, so a 400K run could finish with no log
  [[ -n "${WANDB_PROJECT:-}" ]] || die "ENABLE_WANDB=1 needs WANDB_PROJECT"
  "$PYBIN" -c 'import sys, wandb; sys.exit(0 if wandb.api.api_key else "no W&B key: set WANDB_API_KEY or run wandb login")' || die "W&B is not usable"
fi
[[ "$ADM_BACKEND" == torch && ! -s "$ADM_DIR/inception-2015-12-05.pt" ]] && die "Missing $ADM_DIR/inception-2015-12-05.pt: run fetch_assets.py \$ROOT --only adm"
"$PYBIN" - <<'PY' || die "PyTorch cannot run on every visible GPU (RTX 50xx needs TORCH_CUDA=cu128)"
import torch
assert torch.cuda.device_count() > 0
for i in range(torch.cuda.device_count()):
    assert torch.isfinite((torch.ones(8, 8, device=f"cuda:{i}") @ torch.ones(8, 8, device=f"cuda:{i}")).sum())
print("torch", torch.__version__, "on", torch.cuda.device_count(), "GPU(s) OK")
PY

PRIOR_ARGS=()
if [[ "$EXP" == "coprior_30m_b_400k" ]]; then
  if [[ "$WHAT" == test ]]; then
    export COREG_TEST=1
    STOP_S1=20; SAVE_STEPS="20"; EXTRA_FLAG="--smoke --warmup-steps 10"  # compiled, and crosses the end of warmup
    PRIOR_ARGS=(--prior-hidden 1024 --prior-cond 256 --prior-mlp 768 --prior-depth 12 --prior-cooldown-steps 5)
  else
    STOP_S1=400000; SAVE_STEPS="50000,100000,200000,400000"; EXTRA_FLAG=""
    PRIOR_ARGS=(--prior-hidden 1024 --prior-cond 256 --prior-mlp 768 --prior-depth 12 --prior-cooldown-steps 10000 --diag-every 10000)
  fi
elif [[ "$EXP" == "revo_30m_b_200k" ]]; then
  if [[ "$WHAT" == test ]]; then
    export COREG_TEST=1
    STOP_S1=20; SAVE_STEPS="20"; EXTRA_FLAG="--smoke --warmup-steps 10"  # crosses warmup=10 & dino_freeze=15
    PRIOR_ARGS=(--prior-hidden 1024 --prior-cond 256 --prior-mlp 768 --prior-depth 12 --dino-freeze-step 15 --p-drop-c 0.10 --prior-cooldown-steps 5)
  else
    STOP_S1=200000; SAVE_STEPS="50000,100000,200000"; EXTRA_FLAG=""
    PRIOR_ARGS=(--prior-hidden 1024 --prior-cond 256 --prior-mlp 768 --prior-depth 12 --dino-freeze-step 50000 --p-drop-c 0.10 --prior-cooldown-steps 5000 --diag-every 10000)
  fi
elif [[ "$EXP" == "revo_30m_xl_400k" ]]; then
  if [[ "$WHAT" == test ]]; then
    export COREG_TEST=1
    STOP_S1=20; SAVE_STEPS="20"; EXTRA_FLAG="--smoke --warmup-steps 10"  # crosses warmup=10 & dino_freeze=15
    PRIOR_ARGS=(--prior-hidden 1024 --prior-cond 256 --prior-mlp 768 --prior-depth 12 --dino-freeze-step 15 --p-drop-c 0.10 --prior-cooldown-steps 5)
  else
    STOP_S1=400000; SAVE_STEPS="50000,100000,200000,400000"; EXTRA_FLAG=""
    PRIOR_ARGS=(--prior-hidden 1024 --prior-cond 256 --prior-mlp 768 --prior-depth 12 --dino-freeze-step 50000 --p-drop-c 0.10 --prior-cooldown-steps 10000 --diag-every 10000)
  fi
elif [[ "$WHAT" == test ]]; then
  export COREG_TEST=1
  STOP_S1=20; SAVE_STEPS="20"; EXTRA_FLAG="--smoke --warmup-steps 10"  # compiled, and crosses the end of warmup
else
  STOP_S1=100000; SAVE_STEPS="50000,100000"; EXTRA_FLAG=""
fi

prepare_caches() {
  CUDA_VISIBLE_DEVICES="${GPUS[0]}" "$PYBIN" prepare_caches.py "$EVAL_DIR" --data-dir "$DATA_DIR" > "$LOG.cache.log" 2>&1 || die "prepare_caches failed; see $LOG.cache.log"
}

# usage: run_train [STOP_STEP COOLDOWN_STEPS]   (both default to the full run)
run_train() {
  local stop="${1:-$STOP_S1}" cd_args=()
  [[ -n "${2:-}" ]] && cd_args=(--prior-cooldown-steps "$2")  # argparse keeps the last value
  local rdir="$WORK/$NAME"
  local init_arg=()
  [[ -n "${INIT_FROM:-}" ]] && init_arg=(--init-from "$INIT_FROM")
  local wandb_args=()
  [[ -n "${WANDB_PROJECT:-}" ]]  && wandb_args+=(--wandb-project "$WANDB_PROJECT")
  [[ -n "${WANDB_ENTITY:-}" ]]   && wandb_args+=(--wandb-entity "$WANDB_ENTITY")
  [[ -n "${WANDB_RUN_NAME:-}" ]] && wandb_args+=(--wandb-run-name "$WANDB_RUN_NAME")
  [[ -n "${WANDB_ID:-}" ]]       && wandb_args+=(--wandb-id "$WANDB_ID")
  local plabel="13.53M prior, p_drop_c=0.0"
  [[ "$EXP" == "coprior_30m_b_400k" ]] && plabel="30.86M prior + 10K cooldown, p_drop_c=0.0"
  [[ "$EXP" == "revo_30m_b_200k" ]]    && plabel="REVO 30.86M prior, freeze DINO@50K, p_drop_c=0.10, 5K cooldown"
  [[ "$EXP" == "revo_30m_xl_400k" ]]   && plabel="REVO 30.86M prior, freeze DINO@50K, p_drop_c=0.10, 10K cooldown"
  echo "[$EXP] 1-Stage Online Prior (arch=$ARCH, $plabel, k=4) on GPUs $TRAIN_GPUS -> $rdir"
  if (( NT > 1 )); then
    CUDA_VISIBLE_DEVICES="$TRAIN_GPUS" "$PYBIN" -m torch.distributed.run --standalone --nproc_per_node="$NT" \
      train_1stage_online.py --arch "$ARCH" --run-name "$NAME" --run-dir "$rdir" \
      --data-dir "$DATA_DIR" --eval-dir "$EVAL_DIR" --repa-dir "$REPA_DIR" --state-dir "$OUT/train_state" \
      --stop-step "$stop" --save-steps "$SAVE_STEPS" "${PRIOR_ARGS[@]}" "${cd_args[@]}" "${init_arg[@]}" "${wandb_args[@]}" $EXTRA_FLAG
  else
    CUDA_VISIBLE_DEVICES="$TRAIN_GPUS" "$PYBIN" \
      train_1stage_online.py --arch "$ARCH" --run-name "$NAME" --run-dir "$rdir" \
      --data-dir "$DATA_DIR" --eval-dir "$EVAL_DIR" --repa-dir "$REPA_DIR" --state-dir "$OUT/train_state" \
      --stop-step "$stop" --save-steps "$SAVE_STEPS" "${PRIOR_ARGS[@]}" "${cd_args[@]}" "${init_arg[@]}" "${wandb_args[@]}" $EXTRA_FLAG
  fi
}

run_eval_workers() {
  export EVAL_SHARDS="${EVAL_SHARDS:-$NG}"
  # A killed or failed eval leaves these behind; clear them so a rerun retries instead of hanging or skipping.
  rm -f "$OUT"/jobs/*.lock "$OUT"/jobs/*.fail
  local pids=()
  for g in "${GPUS[@]}"; do
    "$PYBIN" jobs_20261225.py worker --gpu "$g" --run "$KEY" > "$LOG.eval_g${g}.log" 2>&1 &
    pids+=($!)
  done
  local fail=0
  for p in "${pids[@]}"; do wait "$p" || fail=1; done
  "$PYBIN" report_20261225.py
  return "$fail"
}

prepare_caches
if [[ "$WHAT" == eval ]]; then
  run_eval_workers
  exit $?
fi
# Stop at each milestone, score it, resume from latest.pt. Same evals as at the end, but a bad run shows early.
# `touch $OUT/STOP` ends the campaign after the milestone in progress; rerunning the same command (without STOP) continues it.
if [[ "$WHAT" == all && "${MILESTONE_EVAL:-1}" == 1 ]]; then
  MILESTONES=()
  case "$EXP" in
    coprior_30m_b_400k) MILESTONES=(50000 100000 200000) ;;
    revo_30m_b_200k)    MILESTONES=(100000) ;;
    revo_30m_xl_400k)   MILESTONES=(100000 200000) ;;
  esac
  for st in "${MILESTONES[@]}"; do
    ck="$WORK/$NAME/checkpoints/$(printf %07d "$st").pt"
    if [[ ! -s "$ck" ]]; then run_train "$st" 0 || die "1-stage training failed before step $st"; fi
    run_eval_workers || echo "WARNING: eval at step $st had failures (retried at the next milestone); training goes on" >&2
    echo "[$EXP] MILESTONE $st evaluated"
    [[ -e "$OUT/STOP" ]] && { echo "[$EXP] $OUT/STOP found: stopping after step $st"; exit 0; }
  done
fi
run_train || die "1-stage training failed"
if [[ "$WHAT" == train ]]; then
  exit 0
fi
run_eval_workers
