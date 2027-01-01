#!/usr/bin/env bash
# REVO-T2I-B/2 on BLIP3o-256 (9M images), 0 -> 400K, for Table 4 of RAD. One node, 1, 2, 4 or 8 GPUs.
#   bash run.sh run400k     background, does everything: smoke test, data (331 GB), reference, latent cache, training, evaluations.
#                           It stops by itself if the smoke test fails. The same command continues an interrupted run.
#   bash run.sh status      progress        bash run.sh stop    stop        bash run.sh pack    one small archive to send back
#   bash run.sh smoke       foreground: only the smoke test
#   bash run.sh eval400k    background: only the evaluations that are missing
# Optional, never started by the commands above: 'run400k repa' trains the REPA-B/2 baseline with the same data.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
WHAT="${1:-}"; MODES="${2:-revo}"
case "$WHAT" in smoke|run400k|eval400k|status|pack|stop|_run400k|_eval400k) ;; *) sed -n 2,9p run.sh; exit 2 ;; esac
case "$MODES" in revo|repa) ;; *) echo "second argument: nothing (REVO) or repa"; exit 2 ;; esac
source ./env.sh
: "${ROOT:?}" "${OUT_DIR:?}"
say() { echo "[$(date '+%F %T')] $*"; }
die() { say "FAILED: $*"; exit 1; }
alive() { [[ -s "$1" ]] && kill -0 "$(cat "$1")" 2> /dev/null; }

pack() {
  [[ -x "$PYBIN" ]] && "$PYBIN" report.py "$OUT_DIR" > /dev/null || true
  local f="$OUT_DIR/revo_t2i_b2_results.tar.gz"
  (cd "$OUT_DIR" && find . -type f \( -name '*.csv' -o -name '*.json' -o -name '*.jsonl' -o -name '*.md' -o -name '*.txt' -o -name '*.log' -o -path '*/train/samples/*.png' \) -print0 | tar czf "$f.tmp" --null -T -)
  mv "$f.tmp" "$f"; say "results to send back: $f ($(du -h "$f" | cut -f1)). Checkpoints stay in $OUT_DIR/*/train/checkpoints"
}
case "$WHAT" in
  pack) pack; exit 0 ;;
  status)
    for m in smoke run400k eval400k; do
      if alive "$OUT_DIR/$m.pid"; then echo "$m: RUNNING (pid $(cat "$OUT_DIR/$m.pid"))"
      elif [[ -s "$OUT_DIR/$m.rc" ]]; then echo "$m: finished, exit code $(cat "$OUT_DIR/$m.rc")"; else echo "$m: not started, or killed"; fi
    done
    [[ -x "$PYBIN" ]] && "$PYBIN" report.py "$OUT_DIR" status
    for m in run400k eval400k; do [[ -s "$OUT_DIR/logs/$m.log" ]] && { echo "--- $m"; tail -n 4 "$OUT_DIR/logs/$m.log"; }; done
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader; exit 0 ;;
  stop)
    for m in run400k eval400k; do
      alive "$OUT_DIR/$m.pid" || continue
      say "stopping $m"; kill -TERM -- "-$(cat "$OUT_DIR/$m.pid")"
      for _ in $(seq 60); do alive "$OUT_DIR/$m.pid" || break; sleep 1; done
      if alive "$OUT_DIR/$m.pid"; then die "$m is still running"; fi
    done
    say "stopped"; exit 0 ;;
esac

if [[ "$WHAT" != _* ]]; then
  for m in smoke run400k eval400k; do if [[ "${IN_RUN:-0}" != 1 ]] && alive "$OUT_DIR/$m.pid"; then die "$m is already running: see 'status'"; fi; done
  if [[ "$WHAT" != smoke ]]; then
    [[ "$WHAT" == run400k || -s "$OUT_DIR/smoke_ok.json" ]] || die "nothing to evaluate yet: use 'run400k'"
    : > "$OUT_DIR/$WHAT.rc"
    setsid nohup bash run.sh "_$WHAT" "$MODES" < /dev/null >> "$OUT_DIR/logs/$WHAT.log" 2>&1 &
    echo $! > "$OUT_DIR/$WHAT.pid"; sleep 2
    echo "$WHAT ($MODES) runs in the background. Log: $OUT_DIR/logs/$WHAT.log   Progress: bash $PWD/run.sh status"; exit 0
  fi
fi

WHAT="${WHAT#_}"; echo $$ > "$OUT_DIR/$WHAT.pid"
trap 'r=$?; (( r == 0 )) || say "$WHAT stopped with exit code $r"; echo $r > "$OUT_DIR/$WHAT.rc"; : > "$OUT_DIR/$WHAT.pid"' EXIT
trap 'trap - TERM INT EXIT; echo 143 > "$OUT_DIR/$WHAT.rc"; : > "$OUT_DIR/$WHAT.pid"; kill 0; exit 143' TERM INT

if [[ "$WHAT" == run400k && ! -s "$OUT_DIR/smoke_ok.json" ]]; then
  say "smoke test first"; IN_RUN=1 bash run.sh smoke || die "the smoke test failed, so the long run was not started. Logs: the newest $OUT_DIR/smoke_* folder"
  source ./env.sh   # the smoke test may have chosen another NCCL
fi

# ---- GPUs: the largest power of two of the visible ones (the global batch is always 256)
IFS=, read -ra ALL <<< "${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd, -)}"; (( ${#ALL[@]} > 0 )) || die "no GPU"
N=1; while (( N * 2 <= ${#ALL[@]} && N < 8 )); do N=$((N * 2)); done
GPUS=("${ALL[@]:0:N}"); CUDA_VISIBLE_DEVICES="$(IFS=,; echo "${GPUS[*]}")"; export CUDA_VISIBLE_DEVICES
if [[ "${NO_WAIT:-0}" != 1 ]] && nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2> /dev/null | grep -v nvidia-cuda-mps-server | grep .; then
  die "the GPUs are in use by the processes above. Wait for them, or export NO_WAIT=1 to start anyway"
fi
GB=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.total --format=csv,noheader,nounits | sort -n | head -1); L=$((256 / N))
if [[ -z "${MICRO_BS:-}" ]]; then
  if [[ "$WHAT" != smoke ]]; then MICRO_BS="$(cat "$OUT_DIR/micro_bs")"; elif (( GB >= 75000 )); then MICRO_BS=256; elif (( GB >= 30000 )); then MICRO_BS=64; else MICRO_BS=32; fi
fi
if (( MICRO_BS > L )); then MICRO_BS=$L; fi
EVAL_BS="${EVAL_BS:-$(( GB >= 75000 ? 200 : 64 ))}"
CPU=$(( $(nproc) / N )); NUM_WORKERS="${NUM_WORKERS:-$(( CPU > 10 ? 8 : (CPU > 4 ? CPU - 2 : 2) ))}"; CACHE_WORKERS="${CACHE_WORKERS:-$(( CPU > 16 ? 16 : (CPU > 2 ? CPU : 2) ))}"
TR=("$PYBIN" -m torch.distributed.run --standalone --nproc_per_node="$N")
online() { env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE "$@"; }
one() { CUDA_VISIBLE_DEVICES="${GPUS[0]}" "$PYBIN" "$@"; }
waitall() { local r=0 p; for p in "$@"; do wait "$p" || r=1; done; return $r; }

cache() {  # cache DATA LATENTS: one encoder per GPU, finished tars are skipped
  local P=() g
  for ((g = 0; g < N; g++)); do CUDA_VISIBLE_DEVICES="${GPUS[g]}" "$PYBIN" cache_latents.py --data-dir "$1" --out-dir "$2" --num-workers "$CACHE_WORKERS" --shard "$g/$N" & P+=($!); done
  waitall "${P[@]}" && "$PYBIN" cache_latents.py --data-dir "$1" --out-dir "$2" --check
}
train() {  # train MODE DIR DATA LATENTS VAL [flags]
  local m=$1 d=$2 a=$3 l=$4 v=$5; shift 5; mkdir -p "$d"
  "${TR[@]}" train_t2i.py --mode "$m" --run-dir "$d" --data-dir "$a" --latent-dir "$l" --val-pt "$v" --global-bs 256 --micro-bs "$MICRO_BS" --num-workers "$NUM_WORKERS" "$@" >> "$d/stdout.log" 2>&1
}
fid_cell() {  # fid_cell CKPT DIR REF_DIR NAME N STEPS W_PRIOR CLS_SRC: nothing to do when the score exists
  local c=$1 d=$2 ref=$3 name=$4 n=$5 g P=() X=(); [[ -s "$d/fid_$name.json" ]] && return 0
  if [[ "$8" == real ]]; then X=(--ref-imgs "$ref/ref10k_imgs.npy"); fi
  if [[ ! -s "$d/img/$name.npy" ]]; then
    for ((g = 0; g < N; g++)); do
      CUDA_VISIBLE_DEVICES="${GPUS[g]}" "$PYBIN" eval_t2i.py gen-fid --ckpt "$c" --prompts "$ref/prompts_50k.jsonl" --out-dir "$d/img" --cell "$name" --n "$n" --bs "$EVAL_BS" --steps "$6" \
        --prior-steps 10 --w-prior "$7" --cls-src "$8" --shard "$g/$N" ${X[@]+"${X[@]}"} > "$d/gen_${name}_g$g.log" 2>&1 & P+=($!)
    done
    waitall "${P[@]}" || return 1
    "$PYBIN" eval_t2i.py merge-fid --out-dir "$d/img" --cell "$name" --n "$n" || return 1
  fi
  one score_adm.py score "$d/img/$name.npy" "$ref/ref_stats.npz" "$d/fid_$name.json" > "$d/score_$name.log" 2>&1 || return 1
  rm -f "$d/img/$name.npy"
}
ge_cell() {  # ge_cell CKPT DIR NAME STEPS W_PRIOR [flags]: 553 prompts x 4 images
  local c=$1 d=$2 name=$3 st=$4 w=$5 g P=(); shift 5; [[ -s "$d/geneval_$name.json" ]] && return 0
  for ((g = 0; g < N; g++)); do
    CUDA_VISIBLE_DEVICES="${GPUS[g]}" "$PYBIN" eval_t2i.py gen-geneval --ckpt "$c" --geneval-prompts "$PROMPTS_GE" --out-dir "$d/geneval/$name" --steps "$st" --w-prior "$w" --prior-steps 10 --shard "$g/$N" "$@" > "$d/gen_ge_${name}_g$g.log" 2>&1 & P+=($!)
  done
  waitall "${P[@]}" || return 1
  one geneval_score.py "$d/geneval/$name" --outfile "$d/geneval_${name}_results.jsonl" --summary-json "$d/geneval_$name.json" > "$d/score_ge_$name.log" 2>&1
}
score() {  # score MODE STEP
  local m=$1 s=$2 c d x name n st w src F G; c="$OUT_DIR/$m/train/checkpoints/$(printf '%07d.pt' "$s")"; d="$OUT_DIR/$m/eval/$s"
  [[ -e "$d/done" ]] && return 0; [[ -s "$c" ]] || { say "no $c"; return 1; }
  mkdir -p "$d/img" "$d/geneval"; say "evaluate $m at step $s"
  if [[ "$m" == revo && "$s" == 400000 ]]; then
    F=("e50_w1:50000:50:1.0:prior" "e50_w1p5:50000:50:1.5:prior" "e50_w1p75:50000:50:1.75:prior" "e10_w1:50000:10:1.0:prior" "e10_w1p75:50000:10:1.75:prior" "e5_w1p75:50000:5:1.75:prior" "e50_w1_10k:10000:50:1.0:prior" "e50_oracle_10k:10000:50:1.0:real")
    G=("e50_w1:50:1.0" "e50_w1p5:50:1.5" "e50_w1p75:50:1.75" "e10_w1p75:10:1.75")
  elif [[ "$m" == revo ]]; then F=("e50_w1_10k:10000:50:1.0:prior" "e50_w1p75_10k:10000:50:1.75:prior" "e50_oracle_10k:10000:50:1.0:real"); G=("e50_w1:50:1.0" "e50_w1p75:50:1.75")
  elif [[ "$s" == 400000 ]]; then F=("e50:50000:50:1.0:prior" "e10:50000:10:1.0:prior" "e5:50000:5:1.0:prior"); G=("e50:50:1.0" "e10:10:1.0")
  else F=("e50_10k:10000:50:1.0:prior"); G=("e50:50:1.0"); fi
  for x in "${F[@]}"; do IFS=: read -r name n st w src <<< "$x"; fid_cell "$c" "$d" "$REF_DIR" "$name" "$n" "$st" "$w" "$src" || { say "FID cell $name failed: see $d"; return 1; }; done
  for x in "${G[@]}"; do IFS=: read -r name st w <<< "$x"; ge_cell "$c" "$d" "$name" "$st" "$w" || { say "GenEval cell $name failed: see $d"; return 1; }; done
  touch "$d/done"; "$PYBIN" report.py "$OUT_DIR" > /dev/null; say "evaluated $m at step $s"
}

if [[ "$WHAT" == smoke ]]; then
  t0=$SECONDS; : > "$OUT_DIR/smoke_ok.json"; : > "$OUT_DIR/micro_bs"; K="$OUT_DIR/smoke_$(date +%m%d_%H%M%S)"; SD="$ROOT/smoke_data"; mkdir -p "$K/eval/img" "$K/eval/geneval"
  mkdir -p "$DATA_DIR" "$LATENT_DIR"
  have=$(du -sk "$DATA_DIR" "$LATENT_DIR" | awk '{s += $1} END {print int(s / 1048576)}'); free=$(df -Pk "$ROOT" | awk 'NR == 2 {print int($4 / 1048576)}')
  (( free + have >= 620 )) || die "$ROOT has $free GB free and $have GB of this package's data, 620 GB are needed in all: export ROOT=/a/larger/disk"
  if ! "$PYBIN" -c "import torch, timm, diffusers, transformers, webdataset, open_clip, scipy" 2> /dev/null; then
    [[ "$PYBIN" == "$ROOT/venv/bin/python" ]] || die "$PYBIN lacks a package of requirements.txt"
    say "create $ROOT/venv"
    if command -v uv > /dev/null; then { [[ -x "$PYBIN" ]] || uv venv --python 3.11 "$ROOT/venv"; } && uv pip install --python "$PYBIN" --index-strategy unsafe-best-match -r requirements.txt || die "uv pip install"
    else
      python3 -c 'import sys; sys.exit(not (3, 10) <= sys.version_info[:2] <= (3, 12))' || die "install uv (https://docs.astral.sh/uv/) or Python 3.10-3.12"
      { [[ -x "$PYBIN" ]] || python3 -m venv "$ROOT/venv"; } && "$PYBIN" -m pip install -q -r requirements.txt || die "pip install"
    fi
  fi
  say "models and 2 tars per split"
  online "$PYBIN" fetch_blip3o.py --data-dir "$SD/tars" --geneval-prompts "$PROMPTS_GE" --inception "$INCEPTION_PT" --max-shards-per-split 2 > "$K/fetch.log" 2>&1 || { tail -n 20 "$K/fetch.log"; die "downloads"; }
  one test_unit.py > "$K/unit.log" 2>&1 || { tail -n 20 "$K/unit.log"; die "unit tests"; }
  if (( N > 1 )) && ! timeout -k 5 120 "${TR[@]}" nccl_check.py > "$K/nccl.log" 2>&1; then
    say "NCCL hung or failed, trying nvidia-nccl-cu12 2.27.5"
    if [[ ! -s "$NCCL_ALT" ]]; then if command -v uv > /dev/null; then uv pip install --python "$PYBIN" --target "$ROOT/nccl" --no-deps nvidia-nccl-cu12==2.27.5; else "$PYBIN" -m pip install -q --target "$ROOT/nccl" --no-deps nvidia-nccl-cu12==2.27.5; fi || die "nccl download"; fi
    export NCCL_SO="$NCCL_ALT" LD_PRELOAD="$NCCL_ALT"
    timeout -k 5 120 "${TR[@]}" nccl_check.py > "$K/nccl.log" 2>&1 || { tail -n 20 "$K/nccl.log"; die "NCCL: set NCCL_SO to a libnccl.so.2 that works on this machine"; }
    touch "$OUT_DIR/use_nccl_alt"
  fi
  say "reference, latent cache, encoder speed"
  one build_ref50k.py --data-dir "$SD/tars" --out-dir "$SD/ref" --n-ref 128 --n-val 64 --n-ref10k 64 --force > "$K/ref.log" 2>&1 || { tail -n 20 "$K/ref.log"; die "reference"; }
  cache "$SD/tars" "$SD/latents" > "$K/cache.log" 2>&1 || { tail -n 20 "$K/cache.log"; die "latent cache"; }
  P=(); for ((g = 0; g < N; g++)); do CUDA_VISIBLE_DEVICES="${GPUS[g]}" "$PYBIN" cache_latents.py --data-dir "$SD/tars" --out-dir "$SD/latents" --num-workers "$CACHE_WORKERS" --bench 30 --bench-json "$K/bench_$g.json" >> "$K/cache.log" 2>&1 & P+=($!); done
  waitall "${P[@]}" || die "encoder speed: see $K/cache.log"
  F=(--shuffle-buffer 500 --log-every 10 --ckpt-every 50 --n-val 64 --save-steps "" --milestone-every 0 --diag-every 1000 --diag-steps 25)
  R=(--warmup-dino 15 --dino-freeze-step 80 --cls-ramp 10 --pf-ramp 10 --prior-ramp 5 --lam-frozen-ramp 10)   # every phase of the schedule in 140 steps
  while :; do
    T="$K/mb$MICRO_BS"; say "training smoke, micro-batch $MICRO_BS x $((L / MICRO_BS)) on $N GPUs"
    if train revo "$T/revo" "$SD/tars" "$SD/latents" "$SD/ref/val_1024.pt" "${F[@]}" "${R[@]}" --stop-step 25 \
      && train revo "$T/revo" "$SD/tars" "$SD/latents" "$SD/ref/val_1024.pt" "${F[@]}" "${R[@]}" --stop-step 140 --compile-check; then break; fi
    grep -qi "out of memory" "$T"/*/stdout.log || { tail -n 30 "$T"/*/stdout.log; die "training"; }
    (( MICRO_BS >= 16 )) || die "not enough GPU memory"
    say "out of memory"; MICRO_BS=$((MICRO_BS / 2))
  done
  grep -q "\[resume\].* step=25 " "$T/revo/stdout.log" || die "the second launch did not resume"
  say "evaluation smoke"; C="$T/revo/checkpoints/0000140.pt"
  fid_cell "$C" "$K/eval" "$SD/ref" e10 64 10 1.75 prior || { tail -n 15 "$K"/eval/*.log; die "FID path"; }
  fid_cell "$C" "$K/eval" "$SD/ref" oracle 64 10 1.0 real || { tail -n 15 "$K"/eval/*.log; die "oracle path"; }
  ge_cell "$C" "$K/eval" ge 10 1.0 --max-prompts 4 || { tail -n 15 "$K"/eval/*ge*.log; die "GenEval path"; }
  "$PYBIN" check_smoke.py "$K" "$T" "$GB" > "$K/ok.json" || { cat "$K/ok.json"; die "smoke numbers"; }
  echo "$MICRO_BS" > "$OUT_DIR/micro_bs"; cp "$K/ok.json" "$OUT_DIR/smoke_ok.json"; cat "$K/ok.json"; find "$T" -name '*.pt' -type f -delete
  say "SMOKE_OK in $((SECONDS - t0)) s. Next: bash run.sh run400k"; exit 0
fi

BAD=""
if [[ "$WHAT" == run400k ]]; then
  say "data: 331 GB into $DATA_DIR"
  n=0; until online "$PYBIN" fetch_blip3o.py --data-dir "$DATA_DIR" --geneval-prompts "$PROMPTS_GE" --inception "$INCEPTION_PT"; do n=$((n + 1)); (( n < 5 )) || die "download"; say "download stopped, try $((n + 1))"; sleep 60; done
  one build_ref50k.py --data-dir "$DATA_DIR" --out-dir "$REF_DIR" || die "reference"
  say "latent cache in $LATENT_DIR"; cache "$DATA_DIR" "$LATENT_DIR" || die "latent cache"
  for m in $MODES; do
    for s in 100000 200000 400000; do
      n=0
      until [[ -s "$OUT_DIR/$m/train/checkpoints/$(printf '%07d.pt' "$s")" ]]; do
        say "train $m to step $s: $N GPUs, micro-batch $MICRO_BS x $((L / MICRO_BS))"
        if train "$m" "$OUT_DIR/$m/train" "$DATA_DIR" "$LATENT_DIR" "$REF_DIR/val_1024.pt" --stop-step "$s" --save-steps 50000,100000,200000,300000,400000 --milestone-every 0; then continue; fi
        if tail -n 200 "$OUT_DIR/$m/train/stdout.log" | grep -q "Non-finite loss"; then die "NaN or Inf in $m, not restarted: see $OUT_DIR/$m/train/stdout.log"; fi
        n=$((n + 1)); (( n < 3 )) || die "$m stopped 3 times: see $OUT_DIR/$m/train/stdout.log"
        say "training stopped, restart $n from latest.pt"; sleep 10
      done
      score "$m" "$s" || say "WARNING: evaluation of $m at $s failed, it is tried again at the end"
    done
  done
fi
for m in $MODES; do for s in 100000 200000 400000; do score "$m" "$s" || BAD+=" $m:$s"; done; done
"$PYBIN" report.py "$OUT_DIR"; pack
[[ -z "$BAD" ]] || die "not evaluated:$BAD. Rerun the same command"
say "ALL_DONE: $OUT_DIR/REPORT.md"
