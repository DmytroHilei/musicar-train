#!/bin/bash
# Start (or resume) a run in the background, detached from the SSH session:
#   cloud/launch.sh configs/xl_1b.toml [key=value ...]
# - cloud/run_resumable.sh around train.py on all GPUs (restarts from ckpt.pt after a crash)
# - with SYNC_REPO set (cloud/secrets.env): cloud/sync.py ckpt-loop pushes ckpt.pt to that private Hub repo every
#   SYNC_EVERY_MIN minutes (default 60) and once at the end
# Watch: cloud/status.sh <out_dir>. Stop: cloud/stop.sh <out_dir> (saves, then stops; launch again to resume).
set -euo pipefail
cd "$(dirname "$0")/.."
[ $# -ge 1 ] || { echo "usage: cloud/launch.sh <config.toml> [key=value ...]"; exit 1; }
if [ -f cloud/secrets.env ]; then set -a; source cloud/secrets.env; set +a; fi
export HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-1}
OUT=$(.venv/bin/python -c "import sys; from musicar_train.config import load_config; print(load_config(sys.argv[1:]).out_dir)" "$@")
NAME=$(basename "$OUT")
if [ -f "$OUT/wrapper.pid" ] && kill -0 "$(cat "$OUT/wrapper.pid")" 2>/dev/null; then
    echo "already running: wrapper pid $(cat "$OUT/wrapper.pid")"; exit 1
fi
mkdir -p "$OUT" logs
rm -f "$OUT/STOP"
setsid nohup cloud/run_resumable.sh "$OUT" "logs/$NAME.log" "$@" > "logs/$NAME.wrapper.out" 2>&1 < /dev/null &
echo $! > "$OUT/wrapper.pid"
if [ -n "${SYNC_REPO:-}" ]; then
    setsid nohup .venv/bin/python cloud/sync.py ckpt-loop --out-dir "$OUT" --repo "$SYNC_REPO" \
        --every-min "${SYNC_EVERY_MIN:-60}" >> "logs/$NAME.sync.log" 2>&1 < /dev/null &
    echo $! > "$OUT/sync.pid"
fi
echo "started $NAME: wrapper pid $(cat "$OUT/wrapper.pid")${SYNC_REPO:+, checkpoint sync to $SYNC_REPO}"
echo "log:    tail -f logs/$NAME.log"
echo "status: cloud/status.sh $OUT"
echo "stop:   cloud/stop.sh $OUT"
