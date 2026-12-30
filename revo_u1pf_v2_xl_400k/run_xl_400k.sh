#!/usr/bin/env bash
# REVO Pure Unified U1-PF v2, SiT-XL/2, 0 -> 400K. 1, 2, 4 or 8 GPUs of 80 GB or more, one node.
#   bash run_xl_400k.sh smoke       foreground: setup and downloads (about 80 GB), unit tests, 60 real steps with a restart, a tiny evaluation
#   bash run_xl_400k.sh run400k     background: training, FID-10K at 50K/100K/200K/300K, the FID-50K table at 400K, uploads
#   bash run_xl_400k.sh eval400k    background: only the 400K table (downloads the checkpoint from HF if it is not here)
#   bash run_xl_400k.sh status      progress
#   bash run_xl_400k.sh pack        one small archive with every log, table and some images (no checkpoints), to send back
#   bash run_xl_400k.sh stop        stop the background job; the same command continues it from the last 2,500 steps
# export LOCAL_ONLY=1 before 'smoke': no Hugging Face upload and no W&B, no keys needed; everything stays in $ROOT.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1
WHAT="${1:-}"
case "$WHAT" in smoke|run400k|eval400k|status|pack|stop|_run400k|_eval400k) ;; *) sed -n 3,9p run_xl_400k.sh; exit 2 ;; esac
source ./env.sh || exit 1
: "${ROOT:?}" "${OUT_DIR:?}" "${WORK:?}" "${OUT:?}"
say() { echo "[$(date '+%F %T')] $*"; }
die() { say "FAILED: $*"; exit 1; }
alive() { [[ -s "$1" ]] && kill -0 "$(cat "$1")" 2>/dev/null; }

pack() {
  local f="$OUT_DIR/u1pf_v2_xl_results.tar.gz"
  (cd "$OUT_DIR" && find . -path ./_smoke -prune -o -type f \( -name '*.csv' -o -name '*.json' -o -name '*.jsonl' -o -name '*.md' -o -name '*.txt' -o -name '*.log' -o -name 'step_0[0-9][05]0000.png' \) -print0 | tar czf "$f.tmp" --null -T -) && mv "$f.tmp" "$f" && say "results to send back: $f ($(du -h "$f" | cut -f1))"
}
[[ "$WHAT" == pack ]] && { pack; exit; }

if [[ "$WHAT" == status ]]; then
  for m in smoke run400k eval400k; do
    if alive "$OUT_DIR/$m.pid"; then echo "$m: RUNNING (pid $(cat "$OUT_DIR/$m.pid"))"
    elif [[ -s "$OUT_DIR/$m.rc" ]]; then echo "$m: finished, exit code $(cat "$OUT_DIR/$m.rc")"
    else echo "$m: not started, or killed"; fi
  done
  for m in run400k eval400k; do f="$OUT_DIR/logs/$m.log"; [[ -s "$f" ]] && { echo "--- $f"; tail -n 4 "$f"; }; done
  [[ -s "$WORK/wandb_url.txt" ]] && echo "W&B: $(cat "$WORK/wandb_url.txt")"
  [[ -x "$PYBIN" ]] && "$PYBIN" status.py
  tail -n 2 "$OUT/logs/sidecar.log" 2>/dev/null
  [[ -s "$OUT/REPORT.md" ]] && echo "report: $OUT/REPORT.md"
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader
  exit 0
fi
if [[ "$WHAT" == stop ]]; then
  for m in run400k eval400k; do
    alive "$OUT_DIR/$m.pid" || continue
    p=$(cat "$OUT_DIR/$m.pid"); say "stopping $m (pid $p)"; kill -TERM -- "-$p"
    for _ in $(seq 60); do alive "$OUT_DIR/$m.pid" || break; sleep 1; done
    alive "$OUT_DIR/$m.pid" && die "$m is still running"
  done
  say "stopped"; exit 0
fi

if [[ "$WHAT" != _* ]]; then
  for m in smoke run400k eval400k; do alive "$OUT_DIR/$m.pid" && die "$m is already running (pid $(cat "$OUT_DIR/$m.pid")): see 'status'"; done
  if [[ "$WHAT" != smoke ]]; then
    [[ -s "$OUT_DIR/smoke_ok.txt" ]] || die "run 'smoke' first"
    [[ "$LOCAL_ONLY" == 1 ]] || "$PYBIN" creds.py check || die "credentials (or export LOCAL_ONLY=1)"
    : > "$OUT_DIR/$WHAT.rc"
    setsid nohup bash run_xl_400k.sh "_$WHAT" < /dev/null >> "$OUT_DIR/logs/$WHAT.log" 2>&1 &
    echo $! > "$OUT_DIR/$WHAT.pid"; sleep 3
    alive "$OUT_DIR/$WHAT.pid" || [[ "$(cat "$OUT_DIR/$WHAT.rc")" == 0 ]] || { tail -n 5 "$OUT_DIR/logs/$WHAT.log"; die "$WHAT did not start"; }
    echo "$WHAT runs in the background. Log: $OUT_DIR/logs/$WHAT.log   Progress: bash $PWD/run_xl_400k.sh status"
    exit 0
  fi
fi

WHAT="${WHAT#_}"; echo $$ > "$OUT_DIR/$WHAT.pid"; SC=""
HFT="${HF_TOKEN:-}"; unset HF_TOKEN   # only the download and upload steps get the token
trap 'r=$?; echo $r > "$OUT_DIR/$WHAT.rc"; : > "$OUT_DIR/$WHAT.pid"; [[ -n "$SC" ]] && kill "$SC" 2>/dev/null' EXIT
trap 'trap - TERM INT EXIT; echo 143 > "$OUT_DIR/$WHAT.rc"; kill 0; wait; : > "$OUT_DIR/$WHAT.pid"; exit 143' TERM INT

# ---- GPUs: the largest power of two of the visible ones
IFS=, read -ra ALL <<< "${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd, -)}"; (( ${#ALL[@]} > 0 )) || die "no GPU"
N=1; while (( N * 2 <= ${#ALL[@]} && N < 8 )); do N=$((N * 2)); done
GPUS=("${ALL[@]:0:N}"); CUDA_VISIBLE_DEVICES="$(IFS=,; echo "${GPUS[*]}")"; export CUDA_VISIBLE_DEVICES EVAL_SHARDS=$N
if [[ "${NO_WAIT:-0}" != 1 ]] && nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null | grep -v nvidia-cuda-mps-server | grep .; then
  die "the GPUs are in use by the processes above. Wait for them, or export NO_WAIT=1 to start anyway"
fi
L=$((256 / N)); GB=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.total --format=csv,noheader,nounits | sort -n | head -1)
if [[ -z "${MICRO_BS:-}" ]]; then
  if [[ "$WHAT" != smoke && -s "$OUT_DIR/micro_bs" ]]; then MICRO_BS=$(cat "$OUT_DIR/micro_bs"); else MICRO_BS=128; fi
fi
(( MICRO_BS > L )) && MICRO_BS=$L; export MICRO_BS
[[ -n "${ADM_BACKEND:-}" ]] || { [[ -s "$OUT_DIR/adm_backend" ]] && ADM_BACKEND=$(cat "$OUT_DIR/adm_backend"); }; export ADM_BACKEND="${ADM_BACKEND:-torch}"

one() { CUDA_VISIBLE_DEVICES=${GPUS[0]} "$PYBIN" "$@"; }
ck() { printf '%s/checkpoints/%07d.pt' "$WORK" "$1"; }
SCHED=(--wandb-id "${WANDB_ID:-u1pf-v2-xl-400k-s0}")
train_to() {
  [[ -s "$(ck "$1")" ]] && return 0
  say "train to step $1: $N GPUs, micro-batch $MICRO_BS x $((L / MICRO_BS)) accumulation"
  "${TR[@]}" train_xl.py --run-dir "$WORK" --data-dir "$DATA_DIR" --eval-dir "$EVAL_DIR" --repa-dir "$REPA_DIR" --stop-step "$1" --wandb-project "$WANDB_PROJECT" --wandb-entity "$WANDB_ENTITY" "${SCHED[@]}" >> "$OUT/logs/train.log" 2>&1
  [[ -s "$(ck "$1")" ]]
}
score() {  # score STEP: finished files and cells are skipped
  local s=$1 C D p r=0 i pass; C="$(ck "$s")"; D="$OUT/c0_$s"; [[ -e "$OUT/eval_$s.done" ]] && return 0; [[ -s "$C" ]] || { say "no $C"; return 1; }
  say "evaluate step $s, ADM scorer: $ADM_BACKEND"; mkdir -p "$D/jobs" "$ADM_CACHE_DIR"; find "$D/jobs" -type f \( -name '*.lock' -o -name '*.fail' \) -delete   # left behind by a stopped run
  for pass in 1 2; do   # pass 2 only adds the winners of the 400K sweep with 50K images
    [[ $pass == 1 || "$s" == 400000 || "$s" == 60 ]] || break
    one eval_xl.py cls "$C" "$D" "$s" >> "$OUT/logs/cls_$s.log" 2>&1 || return 1
    p=(); for ((i = 0; i < N; i++)); do CUDA_VISIBLE_DEVICES=${GPUS[i]} "$PYBIN" eval_xl.py worker "$C" "$D" "$s" "${GPUS[i]}" >> "$OUT/logs/eval_${s}_g$i.log" 2>&1 & p+=($!); done
    for i in "${p[@]}"; do wait "$i" || r=1; done; (( r == 0 )) || return 1
  done
  if [[ "$s" == 400000 || "$s" == 60 ]] && [[ ! -s "$OUT/latency_$s.json" ]]; then one eval_xl.py latency "$C" "$OUT/latency_$s.json" > "$OUT/logs/latency_$s.log" 2>&1 || say "WARNING: no latency numbers, see $OUT/logs/latency_$s.log"; fi
  touch "$OUT/eval_$s.done"; "$PYBIN" eval_xl.py report > /dev/null; say "evaluated step $s"
}

if [[ "$WHAT" == smoke ]]; then
  t0=$SECONDS; id="u1pf-v2-xl-smoke-$(date +%m%d-%H%M%S)"; S="$OUT_DIR/_smoke/$id"; export OUT="$S/results"; mkdir -p "$OUT/logs"   # a new folder per smoke test
  : > "$OUT_DIR/smoke_ok.txt"; : > "$OUT_DIR/micro_bs"; : > "$OUT_DIR/adm_backend"
  need=130; [[ -s "$DATA_DIR/shards/1023/jpg.bin" ]] || need=230; free=$(df -Pk "$ROOT" | awk 'NR == 2 {print int($4 / 1048576)}')
  (( free >= need )) || die "$ROOT has $free GB free, $need GB are needed: export ROOT=/a/larger/disk"
  if ! "$PYBIN" -c "import torch, timm, diffusers, wandb, scipy, safetensors, huggingface_hub, PIL" 2> /dev/null; then
    [[ "$PYBIN" == "$ROOT/venv/bin/python" ]] || die "$PYBIN lacks a package of requirements-train-cu128.txt"
    say "create $ROOT/venv"
    if command -v uv > /dev/null; then { [[ -x "$PYBIN" ]] || uv venv --python 3.11 "$ROOT/venv"; } && uv pip install --python "$PYBIN" --index-strategy unsafe-best-match -r requirements-train-cu128.txt || die "uv pip install"
    else
      python3 -c 'import sys; sys.exit(not (3, 10) <= sys.version_info[:2] <= (3, 12))' || die "install uv (https://docs.astral.sh/uv/) or Python 3.10-3.12"
      { [[ -x "$PYBIN" ]] || python3 -m venv "$ROOT/venv"; } && "$PYBIN" -m pip install -q -r requirements-train-cu128.txt || die "pip install"
    fi
  fi
  if [[ "$LOCAL_ONLY" == 1 ]]; then say "LOCAL_ONLY=1: no W&B, no Hugging Face upload"; else HF_TOKEN="$HFT" "$PYBIN" creds.py check || die "credentials (or export LOCAL_ONLY=1)"; fi
  say "downloads into $ROOT (skipped when present)"
  env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE -u DIFFUSERS_OFFLINE ${HFT:+HF_TOKEN="$HFT"} "$PYBIN" fetch_assets.py "$ROOT" > "$OUT/logs/fetch.log" 2>&1 || { tail -n 20 "$OUT/logs/fetch.log"; die "downloads"; }
  if [[ ! -x "$ADM_PYTHON" ]] && command -v uv > /dev/null; then
    say "create $ROOT/venv_adm (TensorFlow ADM scorer)"; { uv venv --python 3.11 "$ROOT/venv_adm" && uv pip install --python "$ROOT/venv_adm/bin/python" -r requirements-adm.txt; } > "$OUT/logs/venv_adm.log" 2>&1 || say "TensorFlow is not installable here: the PyTorch scorer will be used"
    source ./env.sh; export OUT="$S/results"
  fi
  one prepare_caches.py "$EVAL_DIR" --data-dir "$DATA_DIR" > "$OUT/logs/cache.log" 2>&1 || { tail -n 20 "$OUT/logs/cache.log"; die "prepare_caches"; }
  one test_unit.py || die "unit tests"
fi

[[ -x "$PYBIN" ]] || die "no Python at $PYBIN: run 'smoke' first"
TR=("$PYBIN" -m torch.distributed.run --standalone --nproc_per_node="$N")

if [[ "$WHAT" == smoke ]]; then
  if (( N > 1 )); then
    if ! timeout -k 5 120 "${TR[@]}" nccl_check.py > "$OUT/logs/nccl.log" 2>&1; then
      say "NCCL hung or failed, trying nvidia-nccl-cu12 2.27.5"
      [[ -s "$NCCL_ALT" ]] || { if command -v uv > /dev/null; then uv pip install --python "$PYBIN" --target "$ROOT/nccl" --no-deps nvidia-nccl-cu12==2.27.5; else "$PYBIN" -m pip install -q --target "$ROOT/nccl" --no-deps nvidia-nccl-cu12==2.27.5; fi; } || die "nccl download"
      export NCCL_SO="$NCCL_ALT" LD_PRELOAD="$NCCL_ALT"
      timeout -k 5 120 "${TR[@]}" nccl_check.py > "$OUT/logs/nccl.log" 2>&1 || { tail -n 20 "$OUT/logs/nccl.log"; die "NCCL: set NCCL_SO to a libnccl.so.2 that works on this machine"; }
      touch "$OUT_DIR/use_nccl_alt"
    fi
    grep "^NCCL" "$OUT/logs/nccl.log"
  fi
  "${TR[@]}" test_ddp.py > "$OUT/logs/ddp.log" 2>&1 || { tail -n 20 "$OUT/logs/ddp.log"; die "gradients of the compiled DDP model"; }
  grep DDP_OK "$OUT/logs/ddp.log"
  while :; do   # halve the micro-batch after an out-of-memory error or a peak above 92% of the card
    export WORK="$S/train_mb$MICRO_BS"; mkdir -p "$WORK"; : > "$OUT/logs/train.log"
    SCHED=(--wandb-id "$id-mb$MICRO_BS" --wandb-name "u1pf_v2_xl_smoke_mb$MICRO_BS" --n-val 256 --n-grad 128 --save-steps 30,60 --warmup-steps 10 --dino-freeze-step 30 --cls-ramp-steps 10 --prior-ramp-steps 10
      --lam-prior-frozen-ramp 10 --pf-ramp 10 --lam-check-step 20 --diag-every 30 --preview-every 30 --ckpt-every 30 --log-every 1 --selfcheck)
    if train_to 30 && train_to 60; then
      V=$("$PYBIN" check_smoke.py "$WORK" vram); say "peak VRAM $V GiB at micro-batch $MICRO_BS"; awk "BEGIN{exit !($V * 1024 <= 0.92 * $GB)}" && break
    else grep -qi "out of memory" "$OUT/logs/train.log" || { tail -n 30 "$OUT/logs/train.log"; die "smoke training"; }; say "out of memory at micro-batch $MICRO_BS"; fi
    (( MICRO_BS >= 16 )) || die "not enough GPU memory"
    find "$WORK/checkpoints" -name '*.pt' -type f -delete; export MICRO_BS=$((MICRO_BS / 2))
  done
  "$PYBIN" check_smoke.py "$WORK" || die "smoke log"
  [[ "$LOCAL_ONLY" == 1 || -s "$WORK/wandb_url.txt" ]] || die "the smoke run did not reach W&B: grep wandb $OUT/logs/train.log"
  export XL_TEST=1 ADM_BACKEND=torch
  score 60 || { tail -n 15 "$OUT"/logs/{cls,eval}_60*.log; die "evaluation"; }
  [[ -s "$OUT/latency_60.json" ]] || { tail -n 15 "$OUT/logs/latency_60.log"; die "latency"; }
  B=torch; [[ -x "$ADM_PYTHON" ]] && one eval_xl.py adm-check "$OUT/c0_60" > "$OUT/logs/adm_check.log" 2>&1 && grep -q TF_OK "$OUT/logs/adm_check.log" && B=tf
  unset XL_TEST
  {
    echo "smoke passed $(date -u '+%F %T') UTC, commit $(git rev-parse --short HEAD 2> /dev/null)"
    "$PYBIN" -c "import torch; print('torch', torch.__version__, torch.cuda.device_count(), 'x', torch.cuda.get_device_name(0))"
    echo "micro-batch $MICRO_BS x $((L / MICRO_BS)), peak VRAM $V GiB, ADM scorer $B"
    "$PYBIN" check_smoke.py "$WORK" time "$OUT/latency_60.json" "$N"; cat "$WORK/wandb_url.txt" 2> /dev/null
  } > "$S/ok.txt"
  [[ "$LOCAL_ONLY" == 1 ]] || HF_TOKEN="$HFT" "$PYBIN" creds.py smoke-ok "$S/ok.txt" || die "cannot write to $HF_REPO: the token needs write access"
  echo "$LOCAL_ONLY" > "$OUT_DIR/local_only"; echo "$MICRO_BS" > "$OUT_DIR/micro_bs"; echo "$B" > "$OUT_DIR/adm_backend"; cp "$S/ok.txt" "$OUT_DIR/smoke_ok.txt"; cat "$OUT_DIR/smoke_ok.txt"
  find "$S" -name '*.pt' -type f -delete   # about 25 GB of smoke checkpoints; the logs stay
  say "SMOKE_OK in $((SECONDS - t0)) s. Next: bash run_xl_400k.sh run400k"
  exit 0
fi

mkdir -p "$WORK" "$OUT/logs"; FIN="$OUT/SIDECAR_FINISH"; [[ -e "$FIN" ]] && mv "$FIN" "$FIN.old"
if [[ "$WHAT" == eval400k && ! -s "$(ck 400000)" ]]; then
  env -u HF_HUB_OFFLINE ${HFT:+HF_TOKEN="$HFT"} "$PYBIN" fetch_assets.py "$ROOT" --ckpt 400000 || die "no $(ck 400000) and no copy on HF"
fi
[[ "$LOCAL_ONLY" == 1 ]] || { HF_TOKEN="$HFT" "$PYBIN" hf_sidecar.py >> "$OUT/logs/sidecar.log" 2>&1 & SC=$!; }
finish() {
  local r=0; "$PYBIN" eval_xl.py report; touch "$FIN"
  [[ -z "$SC" ]] || { wait "$SC"; r=$?; SC=""; tail -n 1 "$OUT/logs/sidecar.log"; }
  pack
  (( r == 0 )) || die "everything is computed, but the upload is incomplete: rerun '$WHAT' to retry it"
  [[ -z "${BAD:-}" ]] || die "not evaluated:$BAD. See $OUT/logs, then rerun '$WHAT'"
  if [[ "$LOCAL_ONLY" == 1 ]]; then say "ALL_DONE $WHAT: $OUT/REPORT.md, checkpoints in $WORK/checkpoints"; else say "ALL_DONE $WHAT: $OUT/REPORT.md, https://huggingface.co/$HF_REPO/tree/main/$HF_PREFIX"; fi
}
BAD=""
if [[ "$WHAT" == eval400k ]]; then score 400000 || BAD=" 400000"; finish; exit 0; fi
for s in 50000 100000 200000 300000 400000; do
  n=0
  until train_to "$s"; do
    tail -n 200 "$OUT/logs/train.log" | grep -q "non-finite value" && die "NaN or Inf in training, not restarted: see $OUT/logs/train.log"
    n=$((n + 1)); (( n < 3 )) || die "training stopped 3 times: see $OUT/logs/train.log"
    say "training stopped, restart $n from latest.pt"; sleep 10
  done
  say "step $s reached"; score "$s" || say "WARNING: evaluation of step $s failed, it is tried again at the end"
done
for s in 50000 100000 200000 300000 400000; do score "$s" || BAD+=" $s"; done
finish
