# Running on rented or cluster GPUs

Everything runs from the repository folder on the GPU machine. Tested on single machines with 1 GPU; the multi-GPU
path (torchrun, DDP) is tested on CPU processes, not yet on a multi-GPU machine.

## 1. Set up a fresh machine

```bash
git clone <this repo> musicar-train && cd musicar-train
cp cloud/secrets.env.example cloud/secrets.env    # optional: HF_TOKEN, WANDB_API_KEY, SYNC_REPO
bash cloud/setup.sh                               # uv venv with the pinned packages, GPU check
```

Needs an NVIDIA driver >= 580 (the CUDA 13.0 wheels), Python is installed by uv. fp8 training needs sm_89 or newer
(RTX 40xx / 50xx, L40S, H100, B200); older GPUs (A100, V100) train in bf16.

## 2. Data

Either build the token stores on the machine (`python prepare.py <MIDI folders or archives> --out data/stores/name`),
or build them once elsewhere and move them through a private Hugging Face dataset repo:

```bash
python cloud/sync.py data-up --repo user/musicar-data data/stores/name_train data/stores/name_validation   # once
DATA_REPO=user/musicar-data bash cloud/setup.sh                    # on the GPU machine: download + sha256 check
```

## 3. Preflight

```bash
.venv/bin/python cloud/preflight.py configs/xl_1b.toml --hours 100 --price 2.5 --smoke
```

Checks the GPUs, stores and disk, benchmarks the real config on every GPU (notes/s, micro-batch, memory), prints the
hours and cost of the planned run and the `max_iters` that fit `--hours`, and with `--smoke` runs 30 real steps with a
SIGTERM stop and a resume. Nothing touches the run's own out_dir.

## 4. Run

```bash
cloud/launch.sh configs/xl_1b.toml [key=value ...]   # background, survives logout; restarts after crashes
cloud/status.sh runs/xl_1b                           # progress, speed, ETA, evaluations, GPUs (-w: live)
cloud/stop.sh runs/xl_1b                             # save ckpt.pt and stop; launch.sh again resumes
```

With `SYNC_REPO=user/xl_1b-ckpt` in `cloud/secrets.env`, launch.sh also pushes the checkpoint to that private repo
every hour and at the end. To continue on another machine: `python cloud/sync.py ckpt-pull --out-dir runs/xl_1b
--repo user/xl_1b-ckpt`, then the same launch command.

## Slurm

`sbatch cloud/slurm.sbatch configs/xl_1b.toml`: one node, all GPUs; the job saves and requeues itself before the time
limit and on preemption until the run is done. Edit the `#SBATCH` lines for the cluster.

## When something goes wrong

- **CUDA out of memory**: on one GPU the run lowers the micro-batch by itself. With several GPUs set
  `micro_batch=` (a divisor of the windows per GPU per step) or `act_ckpt=-1`.
- **fp8 errors**: `fp8=off` (bf16 throughout, slower on sm_89+).
- **compile errors** (missing gcc, old triton): `compile=false` (slower) after installing build-essential.
- **NCCL hangs on start**: check `nvidia-smi topo -m`; `NCCL_P2P_DISABLE=1` on some rented consumer GPUs.
