#!/usr/bin/env bash
# One experiment = one job. Any number of GPUs, A100 or H100; uses the GPUs it can see (CUDA_VISIBLE_DEVICES or the scheduler's choice).
#
#   bash run.sh setup                     # once: python environments, no internet needed
#   bash run.sh <experiment>              # train, then measure. Resubmit the same line to continue after a time limit or a crash.
#   bash run.sh <experiment> test         # optional, a few minutes: 20 training steps and one tiny pass of every measurement
#   bash run.sh <experiment> train|eval   # only one half; eval may run in its own job, next to training or later
#   bash run.sh status | report           # progress | rewrite out/REPORT.md
#
# experiments:  siglip2_b            CoREG, SigLIP2, REPA teacher SigLIP2, SiT-B/2, 200K steps
#               siglip2_b_dinorepa   CoREG, SigLIP2, REPA teacher DINOv2,  SiT-B/2, 200K steps
#               dino_l               CoREG, DINOv2,  REPA teacher DINOv2,  SiT-L/2, 400K steps
#               dino_b_ref           no training: measures the finished DINOv2 SiT-B/2 checkpoints, the baseline of the two above
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"; source ./env.sh
trap 'trap - TERM INT; kill 0' TERM INT
die() { echo "ERROR: $*" >&2; exit 1; }
usage() { sed -n '2,15p' run.sh; exit 1; }

if [[ "${1:-}" == setup ]]; then
  set -e; PY311="${PY311:-python3.11}"; command -v "$PY311" >/dev/null || die "Python 3.11 not found; set PY311=/path/to/python3.11"
  [[ -f "$ROOT/MANIFEST.tsv" ]] || die "$ROOT/MANIFEST.tsv missing: run fetch_assets.py where there is internet, copy the folder here, set ROOT"
  "$PY311" - "$ROOT" <<'PY'
import sys
from pathlib import Path
root = Path(sys.argv[1]); rows = [l.split("\t") for l in (root / "MANIFEST.tsv").read_text().splitlines()]
bad = [n for s, n in rows if not (root / n).is_file() or (root / n).stat().st_size != int(s)]
if bad: sys.exit(f"{len(bad)} files missing or truncated, e.g. {bad[:5]}: copy the folder again (keep symlinks: rsync -a or tar)")
print(f"{len(rows)} files OK")
PY
  if [[ ! -f "$ROOT/venv/.ok" ]]; then rm -rf "$ROOT/venv"; "$PY311" -m venv "$ROOT/venv"; "$ROOT/venv/bin/python" -m pip install -q --no-index --find-links "$ROOT/wheels/train" -r <(grep -v '^--' requirements-train.txt); touch "$ROOT/venv/.ok"; fi
  if [[ ! -f "$ROOT/venv_adm/.ok" ]]; then rm -rf "$ROOT/venv_adm"; "$PY311" -m venv "$ROOT/venv_adm"; "$ROOT/venv_adm/bin/python" -m pip install -q --no-index --find-links "$ROOT/wheels/adm" -r requirements-adm.txt; touch "$ROOT/venv_adm/.ok"; fi
  echo "SETUP DONE. Next: bash run.sh siglip2_b"; exit 0
fi

command -v "$PYBIN" >/dev/null || die "no python environment in $ROOT: run 'bash run.sh setup' (or set ROOT)"
mkdir -p "$OUT/logs" "$OUT/train_state" "$OUT/jobs"
case "${1:-}" in
  status) exec "$PYBIN" p33_jobs.py status ;;
  report) "$PYBIN" p33_report.py && echo "$OUT/REPORT.md"; exit ;;
  siglip2_b) KEY=S1 NAME=siglip2_b_200k SIZE=B SEM=siglip2 TEACHER=siglip2 STOP=200000 CKPTS=25000,50000,100000,200000 ;;
  siglip2_b_dinorepa) KEY=S2 NAME=siglip2_b_dinorepa_200k SIZE=B SEM=siglip2 TEACHER=dinov2 STOP=200000 CKPTS=25000,50000,100000,200000 ;;
  dino_l) KEY=L NAME=dino_l_400k SIZE=L SEM=dinov2 TEACHER=dinov2 STOP=400000 CKPTS=100000,200000,300000,400000 ;;
  dino_b_ref) KEY=REF NAME="" ;;
  *) usage ;;
esac
WHAT="${2:-all}"; [[ "$WHAT" =~ ^(all|train|eval|test)$ ]] || usage

# ---- GPUs: training uses the largest power of two, left-over GPUs start measuring at once
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then GPU_LIST="$CUDA_VISIBLE_DEVICES"; else GPU_LIST=$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd, -); fi
IFS=, read -ra GPUS <<< "$GPU_LIST"; NG=${#GPUS[@]}; (( NG > 0 )) || die "no GPU visible"
NT=1; while (( NT * 2 <= NG && NT * 2 <= ${MAX_TRAIN_GPUS:-8} )); do NT=$((NT * 2)); done
TRAIN_GPUS=$(IFS=,; echo "${GPUS[*]:0:NT}")
LOG="$OUT/logs/${1}"; echo "[$1] $WHAT on $NG GPU(s): $(CUDA_VISIBLE_DEVICES=$GPU_LIST "$PYBIN" -c 'import torch; print(torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory / 2**30), "GiB")'); logs in $OUT/logs"

ready() {  # decoded evaluation images; does the FID evaluator (TensorFlow) see this GPU?
  CUDA_VISIBLE_DEVICES=${GPUS[0]} "$PYBIN" prepare_caches.py "$EVAL_DIR" > "$LOG.caches.log" 2>&1 || die "prepare_caches failed, see $LOG.caches.log"
  if [[ -z "${ADM_REQUIRE_GPU:-}" ]]; then
    if CUDA_VISIBLE_DEVICES=${GPUS[0]} LD_LIBRARY_PATH="$ADM_LD_LIBRARY_PATH" timeout 300 "$ADM_PYTHON" -c "
import tensorflow as tf
with tf.device('/GPU:0'): tf.nn.conv2d(tf.random.normal([2,16,16,3]), tf.random.normal([3,3,3,4]), 1, 'SAME').numpy()" >/dev/null 2>&1; then export ADM_REQUIRE_GPU=1; else export ADM_REQUIRE_GPU=0; echo "FID evaluator runs on the CPU (a few minutes per 10K images instead of about one)"; fi
  fi
}
workers() { local g; for g in "$@"; do "$PYBIN" p33_jobs.py worker --gpu "$g" --run "$KEY" >> "$LOG.eval.log" 2>&1 & done; }

train_cmd() {  # $1 = work root, rest = extra options
  local wr=$1; shift
  local c=(train_reg_vreg.py --mode coreg --num-unfrozen 4 --repa-to-encoder --beta 0.03 --lambda-repa 0.5 --sigma-0 0.1 --lr-sit 1e-4 --lr-dino 2e-5 --warmup-steps 5000 --seed 0
    --model-size $SIZE --sem-encoder $SEM --repa-teacher $TEACHER --sem-scale "${SEM_SCALE:-match}" --num-workers "${WORKERS:-8}" --grad-accum "$GA" --allow-ga-change
    --data-dir "$DATA_DIR" --eval-dir "$EVAL_DIR" --adm-dir "$ADM_DIR" --repa-dir "$REPA_DIR" --gd-dir "$GD_DIR" --fid-steps "" --local-only --run-name "$NAME" --work-root "$wr" "$@")
  if (( NT == 1 )); then CUDA_VISIBLE_DEVICES=$TRAIN_GPUS "$PYBIN" "${c[@]}"; else CUDA_VISIBLE_DEVICES=$TRAIN_GPUS "$PYBIN" -m torch.distributed.run --standalone --nproc_per_node $NT "${c[@]}"; fi
}
# gradient accumulation: start from a size that should fit, double it after an out-of-memory error. The global batch is always 256.
first_ga() {
  local gib; gib=$(CUDA_VISIBLE_DEVICES=${GPUS[0]} "$PYBIN" -c 'import torch; print(int(torch.cuda.get_device_properties(0).total_memory / 2**30))')
  "$PYBIN" -c "
m, lb = {'B': (7, 0.20), 'L': (14, 0.42)}['$SIZE'], 256 // $NT
ga = 1
while ga < lb and m[0] + m[1] * lb / ga > 0.85 * $gib: ga *= 2
print(ga)"
}
grow_ga() { (( GA * 2 <= 256 / NT )) && GA=$((GA * 2)) && echo "$GA" > "$OUT/train_state/$NAME.ga_$NT" && echo "out of memory: grad-accum is now $GA"; }
oom() { tail -c 20000 "$1" | grep -q "OutOfMemoryError"; }

train() {
  local ST="$OUT/train_state/$NAME" rc tries=0 hb
  [[ -f "$ST.ended" ]] && { echo "training already ended: $(cat "$ST.ended")"; return; }
  exec 9> "$ST.lock"; flock -n 9 || die "another job is training $1 right now"
  ( while kill -0 $$ 2>/dev/null; do touch "$ST.alive"; sleep 60; done ) 9>&- & hb=$!
  GA="${GA:-$(cat "$ST.ga_$NT" 2>/dev/null || first_ga)}"
  while :; do
    echo "$(date -u +%FT%TZ) training $1 on $NT GPU(s), $((256 / NT / GA)) images per GPU and micro-batch, $GA micro-batches"
    train_cmd "$ROOT/work" --stop-step $STOP --fixed-ckpt-steps $CKPTS --diag-every 25000 --log-every 100 --save-every 2500 > "$LOG.train.last.log" 2>&1 9>&-; rc=$?
    cat "$LOG.train.last.log" >> "$LOG.train.log"
    (( rc == 0 )) && { echo finished > "$ST.ended"; break; }
    [[ -f "$ROOT/work/runs/$NAME/nonfinite_failure.json" ]] && { echo "nonfinite gradient: stopped for good, see nonfinite_failure.json" > "$ST.ended"; break; }
    if oom "$LOG.train.last.log" && grow_ga; then continue; fi
    tries=$((tries + 1)); echo "$(date -u +%FT%TZ) rc=$rc restart $tries" | tee -a "$ST.restarts"
    (( tries >= ${MAX_RESTARTS:-5} )) && { kill $hb; rm -f "$ST.alive"; "$PYBIN" p33_report.py; die "training failed $tries times; last lines: $(tail -3 "$LOG.train.last.log")"; }
    sleep 20
  done
  kill $hb 2>/dev/null; rm -f "$ST.alive"; exec 9>&-; echo "training: $(cat "$ST.ended")"
}

smoke() {
  local T="$ROOT/test_$1" L="$LOG.test.log"; rm -rf "$T"; mkdir -p "$T/out"; : > "$L"
  CUDA_VISIBLE_DEVICES=${GPUS[0]} "$PYBIN" test_encoders.py --eval-dir "$EVAL_DIR" --out "$OUT/encoder_check.json" >> "$L" 2>&1 || die "encoder check, see $L"
  if [[ $KEY != REF ]]; then
    GA="${GA:-$(first_ga)}"; while :; do train_cmd "$T/work" --smoke-mode > "$L.train" 2>&1 && break; oom "$L.train" && grow_ga && continue; tail -20 "$L.train"; die "20 training steps failed, see $L.train"; done
    grep -h "SMOKE PASS" "$L.train"
  fi
  local g; for g in "${GPUS[@]}"; do P33_TEST=1 ROOT="$T" OUT="$T/out" "$PYBIN" p33_jobs.py worker --gpu "$g" --run "$KEY" >> "$L" 2>&1 & done; wait
  local bad; bad=$(ls "$T"/out/jobs/*.failed 2>/dev/null); [[ -z "$bad" ]] || { for g in $bad; do echo "## $g"; tail -15 "${g%.failed}.log"; done; die "measurements failed"; }
  echo "TEST PASS: $(ls "$T"/out/jobs/*.done | wc -l) measurements. Next: bash run.sh $1"; rm -rf "$T"
}

ready
[[ -f "$OUT/encoder_check.json" || "$WHAT" == test ]] || CUDA_VISIBLE_DEVICES=${GPUS[0]} "$PYBIN" test_encoders.py --eval-dir "$EVAL_DIR" --out "$OUT/encoder_check.json" > "$LOG.encoders.log" 2>&1 || die "encoder check, see $LOG.encoders.log"
case "$WHAT" in
  test) smoke "$1" ;;
  train) [[ $KEY == REF ]] && die "dino_b_ref has no training"; train "$1" ;;
  eval) workers "${GPUS[@]}"; wait ;;
  all) if [[ $KEY != REF ]]; then touch "$OUT/train_state/$NAME.alive"; workers "${GPUS[@]:NT}"; train "$1"; workers "${GPUS[@]:0:NT}"; else workers "${GPUS[@]}"; fi; wait ;;
esac
"$PYBIN" p33_report.py; [[ "$WHAT" == test ]] || echo "$1 $WHAT: done. Results: $OUT/REPORT.md"
