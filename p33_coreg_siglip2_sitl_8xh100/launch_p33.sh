#!/usr/bin/env bash
# P3.3 on one 8x H100 machine: two SigLIP2 arms on SiT-B/2 (200K), CoREG-Full on SiT-L/2 (400K), everything measured while training.
#
#   bash launch_p33.sh preflight   # tests, 20-step smoke of all three runs, token scale check, one tiny pass of every measurement
#   bash launch_p33.sh start       # start (or continue) everything in the background; survives logout
#   bash launch_p33.sh status      # steps, speed, jobs, GPUs, disk
#   bash launch_p33.sh stop        # stop everything that `start` started; `start` continues from the last checkpoint
#   bash launch_p33.sh report      # rewrite out/REPORT.md now (it is also rewritten after every measurement)
#   bash launch_p33.sh retry       # measure failed jobs again
#
# GPU use (override with env): S1 on 0, S2 on 1, SiT-L on 2,3,4,5, measurements on 6,7. A GPU whose training has ended joins the measurements.
set -uo pipefail
cd "$(dirname "$0")"; source ./env.sh
S1_GPUS="${S1_GPUS:-0}" S2_GPUS="${S2_GPUS:-1}" L_GPUS="${L_GPUS:-2,3,4,5}" EVAL_GPUS="${EVAL_GPUS:-6,7}"
SEM_SCALE="${SEM_SCALE:-match}"     # match: SigLIP2 token times one fixed constant so that its RMS equals DINOv2's; 1: raw token
WORKERS_B="${WORKERS_B:-12}" WORKERS_L="${WORKERS_L:-8}"      # data-loading processes per GPU
LOGS="$OUT/logs"; STATE="$OUT/train_state"; mkdir -p "$LOGS" "$STATE" "$OUT/jobs"
N_OF() { awk -F, '{print NF}' <<< "$1"; }

run_args() {   # common CoREG-Full recipe (P2.2 / P3.1), then what differs
  local c=(--mode coreg --num-unfrozen 4 --repa-to-encoder --beta 0.03 --lambda-repa 0.5 --sigma-0 0.1 --lr-sit 1e-4 --lr-dino 2e-5 --warmup-steps 5000 --seed 0
           --data-dir "$DATA_DIR" --eval-dir "$EVAL_DIR" --adm-dir "$ADM_DIR" --repa-dir "$REPA_DIR" --gd-dir "$GD_DIR" --fid-steps "" --local-only)
  case "$1" in
    S1) NAME=p33-s1-siglip2-sitb-200k;          GPUS=$S1_GPUS; STOP=200000; c+=(--model-size B --sem-encoder siglip2 --repa-teacher siglip2 --sem-scale "$SEM_SCALE" --num-workers "$WORKERS_B" --fixed-ckpt-steps 25000,50000,100000,200000);;
    S2) NAME=p33-s2-siglip2-dinorepa-sitb-200k; GPUS=$S2_GPUS; STOP=200000; c+=(--model-size B --sem-encoder siglip2 --repa-teacher dinov2  --sem-scale "$SEM_SCALE" --num-workers "$WORKERS_B" --fixed-ckpt-steps 25000,50000,100000,200000);;
    L)  NAME=p33-l-coreg-sitl-400k;             GPUS=$L_GPUS;  STOP=400000; c+=(--model-size L --sem-encoder dinov2  --repa-teacher dinov2  --num-workers "$WORKERS_L" --fixed-ckpt-steps 100000,200000,300000,400000);;
    *) echo "unknown run $1"; exit 1;;
  esac
  ARGS=("${c[@]}"); GA="$(cat "$OUT/ga_$1" 2>/dev/null || echo 1)"
}
train_cmd() {  # $1 = run key, rest = extra trainer options; uses NAME GPUS ARGS GA
  local key=$1; shift; local n; n=$(N_OF "$GPUS")
  if (( n == 1 )); then CUDA_VISIBLE_DEVICES=$GPUS "$PYBIN" train_reg_vreg.py "${ARGS[@]}" --grad-accum "$GA" "$@"
  else CUDA_VISIBLE_DEVICES=$GPUS "$PYBIN" -m torch.distributed.run --nnodes 1 --nproc_per_node "$n" --master_addr 127.0.0.1 --master_port "${PORT:-29533}" train_reg_vreg.py "${ARGS[@]}" --grad-accum "$GA" "$@"; fi
}

lane() {       # one training run, then its GPUs measure
  run_args "$1"; local tries=0 rc RUN_DIR="$ROOT/work/runs/$NAME"
  if [[ ! -f "$STATE/$NAME.ended" ]]; then
    while :; do
      train_cmd "$1" --run-name "$NAME" --work-root "$ROOT/work" --stop-step "$STOP" --diag-every 25000 --log-every 100 --save-every 5000 >> "$LOGS/train_$1.log" 2>&1; rc=$?
      [[ $rc -eq 0 ]] && { echo finished > "$STATE/$NAME.ended"; break; }
      if [[ -f "$RUN_DIR/nonfinite_failure.json" ]]; then echo "nonfinite gradient: stopped for good, see nonfinite_failure.json" > "$STATE/$NAME.ended"; break; fi
      tries=$((tries + 1)); echo "$(date -u +%FT%TZ) rc=$rc restart $tries" >> "$STATE/$NAME.restarts"
      (( tries >= ${MAX_RESTARTS:-20} )) && { echo "gave up after $tries restarts (rc=$rc)" > "$STATE/$NAME.ended"; break; }
      sleep 60
    done
  fi
  local g; for g in ${GPUS//,/ }; do worker "$g" & done; wait
}
worker() { "$PYBIN" p33_jobs.py worker --gpu "$1" >> "$LOGS/worker_gpu$1.log" 2>&1; }

start() {
  [[ -f "$OUT/preflight.pass" ]] || { echo "run 'bash launch_p33.sh preflight' first"; exit 1; }
  if [[ -f "$STATE/pid" ]] && kill -0 "$(cat "$STATE/pid")" 2>/dev/null; then echo "already running (pid $(cat "$STATE/pid"))"; exit 1; fi
  # setsid puts the whole tree into one session so that `stop` reaches exactly these processes
  nohup setsid bash "$PWD/launch_p33.sh" _main > "$LOGS/main.log" 2>&1 < /dev/null & 
  sleep 3; echo "started (pid $(cat "$STATE/pid")). Progress: bash launch_p33.sh status. Results: $OUT/REPORT.md"
}
main_() {
  echo $$ > "$STATE/pid"; git rev-parse HEAD > "$OUT/code_commit" 2>/dev/null
  local r g; for r in S1 S2 L; do lane "$r" & sleep 5; done
  for g in ${EVAL_GPUS//,/ }; do worker "$g" & done
  wait; "$PYBIN" p33_report.py; echo "ALL DONE $(date -u +%FT%TZ)"
}
stop() {
  local p; p=$(cat "$STATE/pid" 2>/dev/null) || { echo "not running"; return; }
  # sessions of the tree: the main one plus one per running measurement (p33_jobs starts each job in its own session)
  local tree; tree=$("$PYBIN" - "$p" <<'PY'
import subprocess, sys
rows = [tuple(map(int, l.split())) for l in subprocess.run(["ps", "-eo", "pid=,ppid="], capture_output=True, text=True).stdout.splitlines()]
kids, out, todo = {}, [], [int(sys.argv[1])]
for a, b in rows: kids.setdefault(b, []).append(a)
while todo:
    q = todo.pop(); out.append(q); todo += kids.get(q, [])
print(*out if any(a == int(sys.argv[1]) for a, _ in rows) else ())
PY
); [[ -n "$tree" ]] || { echo "not running"; rm -f "$STATE/pid"; return; }
  kill -TERM $tree 2>/dev/null; sleep 8; kill -KILL $tree 2>/dev/null; rm -f "$STATE/pid"; echo "stopped"
}

status() {
  local r; for r in S1 S2 L; do run_args "$r"; local c="$ROOT/work/runs/$NAME/train_log.csv"
    [[ -f "$c" ]] && tail -1 "$c" | awk -F, -v r="$r" -v s="$STOP" '{printf "%-3s step %d/%d  img %.4f  sem %.4f  rms %.3f  cos %.3f  %.2f it/s  %.1f h left\n",r,$1,s,$3,$4,$16,$19,$20,($20>0)?(s-$1)/$20/3600:0}' || echo "$r  not started"
    [[ -f "$STATE/$NAME.ended" ]] && echo "    $(cat "$STATE/$NAME.ended")"; done
  "$PYBIN" p33_jobs.py list | awk '$1!="233"{n[$1]++} END{for(k in n) if (k ~ /^(done|failed|running|ready|waiting|impossible)$/) printf "%s %d  ",k,n[k]; print ""}'
  "$PYBIN" p33_jobs.py list | grep -E '^(running|failed)' || true
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader; df -h "$ROOT" | tail -1; ls -la "$OUT"/REPORT*.md 2>/dev/null
}

preflight() {
  local T="$ROOT/preflight" t0=$SECONDS L="$LOGS/preflight.log" r; : > "$L"; rm -rf "$T"; mkdir -p "$T"; rm -f "$OUT/preflight.pass"
  step() { echo "== $(date -u +%T) $*" | tee -a "$L"; }
  die() { echo "PREFLIGHT FAILED: $*. Send $L" | tee -a "$L"; exit 1; }
  [[ -n "${ALLOW_BUSY:-}" || -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]] || die "GPUs are busy"
  local free; free=$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc 0-9); (( free >= ${MIN_FREE_GB:-150} )) || die "only ${free} GB free in $ROOT, need 150"
  step "CPU tests: multi-GPU gradient equals single-GPU gradient; routing"
  "$PYBIN" test_ddp_equivalence.py >> "$L" 2>&1 || die "test_ddp_equivalence"; "$PYBIN" test_routing.py >> "$L" 2>&1 || die "test_routing"
  step "encoder checks: token scale, attention formulas, adaptive = frozen before training"
  CUDA_VISIBLE_DEVICES=${EVAL_GPUS%%,*} "$PYBIN" test_encoders.py --eval-dir "$EVAL_DIR" --out "$OUT/encoder_check.json" 2>&1 | tee -a "$L" | tail -4; [[ ${PIPESTATUS[0]} -eq 0 ]] || die "test_encoders"
  step "20-step smoke of S1, S2, L (encoder unfreezes at step 5; routing assertions; checkpoint reload)"
  local pids=() ; for r in S1 S2 L; do ( run_args $r; train_cmd $r --run-name "$NAME" --work-root "$T/work" --smoke-mode > "$LOGS/smoke_$r.log" 2>&1 ) & pids+=($!); [[ -n "${SERIAL:-}" ]] && wait $!; done; local p; for p in "${pids[@]}"; do wait "$p"; done
  for r in S1 S2 L; do grep -q "SMOKE PASS" "$LOGS/smoke_$r.log" || { tail -20 "$LOGS/smoke_$r.log" >> "$L"; die "smoke $r (see $LOGS/smoke_$r.log)"; }; echo "  $r $(grep -o 'sps=.*' "$LOGS/smoke_$r.log" | tail -1)" | tee -a "$L"; done
  step "one tiny pass of every kind of measurement on the smoke checkpoints"
  local g w=(); for g in ${PREFLIGHT_GPUS:-$(seq -s' ' 0 $(( $(nvidia-smi -L | wc -l) - 1 )))}; do P33_TEST=1 ROOT="$T" OUT="$T/out" "$PYBIN" p33_jobs.py worker --gpu "$g" >> "$LOGS/preflight_jobs.log" 2>&1 & w+=($!); done; for p in "${w[@]}"; do wait "$p"; done
  local bad; bad=$(ls "$T"/out/jobs/*.failed 2>/dev/null); [[ -z "$bad" ]] || { for p in $bad; do tail -15 "${p%.failed}.log" >> "$L"; done; die "measurement jobs: $bad"; }
  [[ -s "$T/out/REPORT.md" ]] || die "no report written"; local n; n=$(ls "$T"/out/jobs/*.done | wc -l); echo "  $n measurement jobs passed" | tee -a "$L"
  rm -rf "$T/samples" "$T/work"; date -u > "$OUT/preflight.pass"; step "PREFLIGHT PASS after $(( (SECONDS - t0) / 60 )) min. Next: bash launch_p33.sh start"
}

case "${1:-}" in
  preflight) preflight ;; start) start ;; _main) main_ ;; stop) stop ;; status) status ;;
  report) "$PYBIN" p33_report.py ;; retry) "$PYBIN" p33_jobs.py retry; echo "now: bash launch_p33.sh start (or wait for the running workers)" ;;
  *) sed -n '2,13p' "$0"; exit 1 ;;
esac
