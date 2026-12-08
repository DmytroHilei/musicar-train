#!/bin/bash
# A quick look at a run: progress, speed, ETA, last evaluations, errors, GPUs, disk.
#   cloud/status.sh <out_dir>          # once
#   cloud/status.sh <out_dir> -w       # refresh every 10 s until Ctrl-C (the run keeps going)
cd "$(dirname "$0")/.."
OUT=${1:?usage: cloud/status.sh <out_dir> [-w]}
NAME=$(basename "$OUT")
alive() { [ -f "$1" ] && kill -0 "$(cat "$1")" 2>/dev/null && echo running || echo "not running"; }
show() {
    echo "$NAME | wrapper: $(alive "$OUT/wrapper.pid") | sync: $(alive "$OUT/sync.pid")" \
         "$( [ -f "$OUT/DONE" ] && echo '| DONE')$( [ -f "$OUT/STOP" ] && echo '| STOP requested')  [$(date '+%F %T')]"
    python3 - "$OUT/progress.json" <<'PY'
import json, sys, time
try:
    p = json.load(open(sys.argv[1]))
except (OSError, ValueError):
    sys.exit(print('no progress.json yet'))
age = time.time() - p['updated']
val = p.get('val_loss')
print(f"step {p['iter']:,}/{p['max_iters']:,} ({p['iter'] / p['max_iters']:.1%}) | train loss {p.get('loss') or 0:.4f} | "
      f"val {'-' if val is None else f'{val:.4f}'} (best {p['best_val_loss']:.4f}) | "
      f"{p.get('notes_per_s') or 0:,.0f} notes/s | eta {p.get('eta_h') or 0:.1f} h | updated {age / 60:.0f} min ago")
PY
    echo "--- last evaluations"
    grep -E "^eval " "logs/$NAME.log" 2>/dev/null | tail -3
    echo "--- wrapper / errors"
    grep -E "^\[wrapper\]|Traceback|Error|CUDA OOM" "logs/$NAME.log" 2>/dev/null | tail -4
    echo "--- GPUs"
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu \
               --format=csv,noheader 2>/dev/null
    tail -1 "logs/$NAME.sync.log" 2>/dev/null
    echo "--- disk: $(df -h . | awk 'NR==2 {print $4 " free"}')"
}
if [ "${2:-}" = -w ]; then
    while true; do out=$(show 2>&1); clear; echo "$out"; sleep 10; done
else
    show
fi
