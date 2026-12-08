#!/bin/bash
# Graceful stop: every training process saves ckpt.pt after its current step and exits; no restart; a final
# checkpoint push when SYNC_REPO is set. Resume with the same cloud/launch.sh command (on this or another machine
# after cloud/sync.py ckpt-pull).
#   cloud/stop.sh <out_dir>
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=${1:?usage: cloud/stop.sh <out_dir>}
if [ -f cloud/secrets.env ]; then set -a; source cloud/secrets.env; set +a; fi
touch "$OUT/STOP"
TR=$(cat "$OUT/torchrun.pid" 2>/dev/null || echo)
if [ -n "$TR" ] && kill -0 "$TR" 2>/dev/null; then
    # the ranks themselves (torchrun's children), so torchrun's own shutdown timeout can't cut a save short
    for pid in $(pgrep -P "$TR"); do echo "SIGTERM -> rank pid $pid"; kill -TERM "$pid"; done
fi
WRAPPER=$(cat "$OUT/wrapper.pid" 2>/dev/null || echo)
for _ in $(seq 1 180); do
    [ -n "$WRAPPER" ] && kill -0 "$WRAPPER" 2>/dev/null || break
    sleep 5
done
[ -n "$WRAPPER" ] && kill -0 "$WRAPPER" 2>/dev/null && echo "WARNING: still running after 15 min"
SYNC=$(cat "$OUT/sync.pid" 2>/dev/null || echo)
if [ -n "$SYNC" ]; then
    kill "$SYNC" 2>/dev/null
    [ -n "${SYNC_REPO:-}" ] && .venv/bin/python cloud/sync.py ckpt-push --out-dir "$OUT" --repo "$SYNC_REPO"
fi
echo "stopped; ckpt.pt: $(date -r "$OUT/ckpt.pt" '+%F %T' 2>/dev/null || echo none)"
