#!/bin/bash
# One node of a Slurm cluster, all its GPUs. The job stops itself before the time limit (max_minutes), saves ckpt.pt
# and requeues; a preemption (SIGTERM) does the same. Each requeue resumes from ckpt.pt until the run is done.
#   sbatch cloud/slurm.sbatch configs/xl_1b.toml [key=value ...]
# Adjust the #SBATCH lines to the cluster (partition, account, GPUs per node, time limit) and keep max_minutes ~15 min
# under the time limit. Multi-node runs (torchrun --nnodes with a rendezvous) are not covered here.
#SBATCH --job-name=musicar
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=64
#SBATCH --time=24:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%j.log
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
if [ -f cloud/secrets.env ]; then set -a; source cloud/secrets.env; set +a; fi
OUT=$(.venv/bin/python -c "import sys; from musicar_train.config import load_config; print(load_config(sys.argv[1:]).out_dir)" "$@")
GPUS=${SLURM_GPUS_ON_NODE:-$(nvidia-smi -L | wc -l)}
.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node="$GPUS" train.py "$@" max_minutes=1425 &
TR=$!
trap 'echo "SIGTERM: saving"; pkill -TERM -P $TR' TERM
wait $TR; code=$?
[ $code -ge 128 ] && { wait $TR; code=$?; }   # the trap ran: wait for the save
if grep -q '"done": true' "$OUT/progress.json" 2>/dev/null; then
    echo "run done"
elif [ -f "$OUT/ckpt.pt" ]; then
    echo "exit $code, not done: requeue"
    scontrol requeue "$SLURM_JOB_ID"
fi
