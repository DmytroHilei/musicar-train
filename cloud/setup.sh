#!/bin/bash
# One-time setup of a fresh Linux GPU machine (vast.ai, Lambda, RunPod, a cluster node, a workstation).
# Re-running is safe: finished steps are skipped.
#   git clone <this repo> musicar-train && cd musicar-train
#   cp cloud/secrets.env.example cloud/secrets.env && nano cloud/secrets.env     # optional: HF_TOKEN, WANDB_API_KEY
#   bash cloud/setup.sh
# DATA_REPO=user/name STORES=a_train,a_validation: also download token stores from a Hugging Face dataset repo
#   (cloud/sync.py data-down, sha256-checked) into data/stores/
# WEIGHTS=musicar-L,musicar-S: also cache released weights for fine-tuning
set -euo pipefail
cd "$(dirname "$0")/.."
step() { echo; echo "=== [setup $(date +%T)] $*"; }
if [ -f cloud/secrets.env ]; then set -a; source cloud/secrets.env; set +a; fi
export HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-1}

step "1/4 system packages"
need=()
for cmd in git curl gcc; do command -v $cmd >/dev/null || need+=($cmd); done
if [ ${#need[@]} -gt 0 ]; then
    if [ "$(id -u)" = 0 ]; then
        apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git curl build-essential
    else
        echo "missing ${need[*]}: install them (gcc is needed by torch.compile)"; exit 1
    fi
fi
gcc --version | head -1

step "2/4 Python 3.12 venv with the pinned packages (uv)"
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
if [ ! -f .venv/.installed ] || [ requirements-lock.txt -nt .venv/.installed ]; then
    [ -d .venv ] || uv venv --python 3.12 --python-preference only-managed .venv
    export UV_HTTP_TIMEOUT=300
    for attempt in 1 2 3; do
        uv pip install --python .venv/bin/python -r requirements-lock.txt \
            --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match && break
        [ $attempt = 3 ] && { echo "package install failed 3 times"; exit 1; }
        echo "install failed, retry in 20 s"; sleep 20
    done
    touch .venv/.installed
fi
.venv/bin/python -c "import torch, torchao; print('torch', torch.__version__, '| torchao', torchao.__version__)"

step "3/4 GPUs"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader
.venv/bin/python - <<'PY'
import torch
assert torch.cuda.is_available(), 'torch sees no CUDA GPU (the CUDA 13.0 wheels need an NVIDIA driver >= 580)'
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f'cuda:{i} {p.name}: sm_{p.major}{p.minor}, {p.total_memory / 2**30:.1f} GB'
          + (', fp8 ok' if (p.major, p.minor) >= (8, 9) else ', no fp8 (bf16 training)'))
x = torch.randn(1024, 1024, device='cuda', dtype=torch.bfloat16)
assert float((x @ x).float().abs().mean()) > 0
PY

step "4/4 data and weights"
if [ -n "${DATA_REPO:-}" ]; then
    .venv/bin/python cloud/sync.py data-down --repo "$DATA_REPO" ${STORES:+--stores "$STORES"}
else
    echo "no DATA_REPO: build stores with prepare.py, or copy them to data/stores/"
fi
if [ -n "${WEIGHTS:-}" ]; then
    for w in ${WEIGHTS//,/ }; do
        .venv/bin/python -c "from musicar_train.checkpoint import resolve; print(resolve('$w'))"
    done
fi
mkdir -p logs runs
echo
echo "SETUP OK. Next: .venv/bin/python cloud/preflight.py <config.toml> [key=value ...]"
