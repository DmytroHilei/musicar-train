#!/bin/bash
# Keeps a training run going: restarts it from out_dir/ckpt.pt after a crash or a lost GPU, up to MAX_RESTARTS times.
#   cloud/run_resumable.sh <out_dir> <log file> <config.toml> [key=value ...]
# Uses every visible GPU (torchrun; GPUS=n for fewer). A stop request (cloud/stop.sh creates out_dir/STOP) ends it.
# Exit codes: 0 = training finished (out_dir/DONE), 1 = gave up, 2 = stopped on request.
cd "$(dirname "$0")/.."
out_dir=$1; log=$2; shift 2
GPUS=${GPUS:-$(nvidia-smi -L 2>/dev/null | wc -l)}
[ "$GPUS" -ge 1 ] || GPUS=1
MAX_RESTARTS=${MAX_RESTARTS:-20}
mkdir -p "$out_dir" "$(dirname "$log")"
for attempt in $(seq 0 "$MAX_RESTARTS"); do
    echo "[wrapper] attempt $attempt $(date '+%F %T') on $GPUS GPU(s)" | tee -a "$log"
    .venv/bin/python -m torch.distributed.run --standalone --nproc_per_node="$GPUS" train.py "$@" \
        "out_dir=\"$out_dir\"" >> "$log" 2>&1 &
    echo $! > "$out_dir/torchrun.pid"
    wait $!
    code=$?
    echo "[wrapper] exit $code $(date '+%F %T')" | tee -a "$log"
    if [ $code -eq 0 ] && grep -q '"done": true' "$out_dir/progress.json" 2>/dev/null; then
        touch "$out_dir/DONE"
        exit 0
    fi
    if [ -f "$out_dir/STOP" ]; then
        echo "[wrapper] STOP requested: not restarting" | tee -a "$log"
        exit 2
    fi
    [ $code -eq 0 ] && continue   # max_minutes reached: go on at once
    sleep 30
done
echo "[wrapper] giving up after $MAX_RESTARTS restarts" | tee -a "$log"
exit 1
