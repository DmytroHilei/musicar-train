# musicar-train

Training, fine-tuning and data preparation for musicar, a note-level MIDI model. One token is one note (pitch,
velocity, duration, time since the previous note, instrument), and the model predicts the next note attribute by
attribute. This repository is the clean training path of the research code behind
[musicar-L](https://huggingface.co/Dimitri-206265/musicar-L) (464M parameters, multi-instrument),
[musicar-S](https://huggingface.co/Dimitri-206265/musicar-S) and
[musicar-S-piano](https://huggingface.co/Dimitri-206265/musicar-S-piano).

The checkpoints and token stores have the same format as the research repo. The released models load here for
fine-tuning and generation, and models trained here load in the musicar pip package and the Hugging Face Space. The
tests check this against the research code: same tokens, same data plan, same optimizer step, same losses and the same
sampled notes from the released weights.

## Quick start

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-lock.txt \
    --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match

# MAESTRO v3 MIDI (https://magenta.tensorflow.org/datasets/maestro), a folder or the zip
.venv/bin/python prepare.py maestro-v3.0.0-midi.zip --out data/stores/maestro
.venv/bin/python train.py configs/smoke.toml                  # 4.7M model, 100 steps, under a minute on a GPU
.venv/bin/python generate.py runs/smoke --new-notes 300       # -> generated.mid
.venv/bin/python generate.py musicar-L --prompt seed.mid --prompt-notes 256 --num-samples 4
```

What the smoke run prints on a laptop RTX 5060 (8 GB), shortened:

```
model      4.7M params, 4 x 256, 4 heads, multi-instrument, context 512 notes; from scratch
train      data/stores/maestro_train: 1,261 files, 6,943,711 notes, 0.12 passes
batch      1 x NVIDIA GeForce RTX 5060 Laptop GPU x micro 16 x accumulation 1 = 16 windows; act_ckpt 0, fp8 on, compile on, bf16
eval 0: val 25.7637 (ce/total 20.9091; pitch 4.935 velocity 3.507 duration 6.273 delta_time 6.195 program 4.855) best
step 50/100 | loss 11.2688 | lr 1.00e-03 | 18 ms | 446,116 notes/s | 0.8 GB | eta 1 s
eval 100: val 10.7142 (ce/total 10.7140; pitch 3.650 velocity 2.426 duration 2.559 delta_time 2.079 program 0.000) best
done: 100 steps in 36 s; best val 10.7142 -> runs/smoke/model_bf16.pt
```

The validation loss is the sum of the per-attribute cross-entropies in nats per note. At the start every head guesses
uniformly (pitch ln 130 = 4.87, velocity ln 32 = 3.47, duration and delta_time ln 512 = 6.24).

## Tools

| Command | What it does |
|---|---|
| `prepare.py <sources> --out data/stores/name` | MIDI folders, .tar / .zip archives or .txt lists -> `name_train` and `name_validation` token stores |
| `train.py <config.toml> [key=value ...]` | trains from scratch or fine-tunes; one GPU, or many with torchrun |
| `generate.py <run dir or Hub model>` | MIDI (and MP3 with `--mp3`) from a run or a released model |
| `export.py <run dir> --out dir [--push user/repo]` | `model.safetensors` + `config.json`, the format of the released models |
| `cloud/` | setup, preflight benchmark, background launch with auto-resume, stop, status, Hub sync, Slurm ([cloud/README.md](cloud/README.md)) |
| `pytest tests` | 32 tests, CPU only (about 1 min) |

## Data

`prepare.py` tokenizes every MIDI file once into a token store: one memory-mapped array of all notes, so datasets much
larger than RAM work. It drops broken files, files under 64 notes and exact duplicates (`--dedup prefix` also drops
files with the same first 128 pitches). About 1% of the files go to validation, chosen by a hash of their notes, so a
rebuild with more files keeps the same split. MAESTRO (1,276 files) takes 20 s on 8 cores.

| Option | Default | What it does |
|---|---|---|
| `--piano` | off | one piano stream (drums dropped, all tracks merged), for piano-only models |
| `--pedal` | off | notes held by the sustain pedal last until the pedal is released |
| `--absolute-time` | off | onset gaps from quantized onsets, so grid-aligned MIDI doesn't drift (below) |
| `--dedup` | exact | `none`, `exact` or `prefix` |
| `--limit N` | all | only the first N files, for quick trials |

Both `--pedal` and `--absolute-time` change the tokenization against the released models, which were trained without
them. musicar-L rounds every gap between onsets to the 20 ms grid on its own, so the rounding adds up: at 120 BPM an
eighth note (0.25 s = 12.5 steps) becomes 12 steps while a quarter note stays 25, and runs of eighths play 4% faster
than the quarter notes around them. With `--absolute-time` every onset stays within 10 ms of its true time.

## Training

```bash
.venv/bin/python train.py configs/small.toml train_data='["data/stores/mydata_train"]'
torchrun --standalone --nproc_per_node=8 train.py configs/xl_1b.toml
```

A config file sets what differs from the defaults in [musicar_train/config.py](musicar_train/config.py); `key=value`
arguments override it. The run writes to `runs/<run_name>`:

| File | What it holds |
|---|---|
| `ckpt.pt` | resumable state, saved every 30 min, at the end, on SIGTERM or Ctrl-C and at `max_minutes` |
| `model_bf16.pt` | bf16 weights at the best validation loss (for `generate.py`, fine-tunes, `export.py`) |
| `settings.json` | every resolved setting: batch split, number of steps, passes per store |
| `progress.json` | latest step, losses, speed, ETA |
| `sample.mid` | the final model continuing a validation piece |

Running the same command again resumes from `ckpt.pt` with the same data order and LR schedule, on any number of
GPUs. In every epoch each note of the data is a training target once. Long files are cut into windows from a random
offset, and the remaining pieces and short files are packed together. Several stores are mixed by `train_weights`.

**Settings to change:**

| Setting | Default | Meaning |
|---|---|---|
| `train_data`, `train_weights`, `val_data` | MAESTRO | stores, their sampling weights, validation stores |
| `instruments` | multi | `multi` (128 GM programs + drums) or `piano` |
| `size` | small | `tiny` 5M, `small` 108M, `medium` 270M, `musicar_l` 464M, `xl` 0.97B, `xxl` 2.0B |
| `block_size` | 2048 | context in notes |
| `max_iters` / `train_notes` / `epochs` | 1 epoch | the first one set decides the length |
| `batch_notes` | 65,536 | notes per optimizer step over all GPUs |
| `learning_rate`, `warmup_iters`, `cooldown_frac` | 1e-3, auto, 0.2 | WSD schedule: warmup, constant, 1 - sqrt decay to 0 |
| `optimizer` | normuon | `normuon`, `muon`, `adamw`, `adamw8bit` |
| `init_from`, `init_ckpt` | scratch | `finetune` from a run, a file or a Hub model |
| `aug_transpose`, `aug_tempo` | ±5, off | augmentation per window |
| `eval_every`, `ckpt_every_min`, `max_minutes`, `wandb` | | evaluation, saving, time limit, logging |
| `micro_batch`, `act_ckpt`, `compile`, `fp8` | auto | memory and speed; found automatically |

Everything under "advanced" in `config.py` is the musicar-L recipe: RoPE, RMSNorm, SwiGLU, QK-norm, instrument and
density conditions with 15% dropout, AdamW betas (0.9, 0.95), gradient clipping 1.0, weight decay 0.1. They need no
change for a normal run.

**Memory and speed** are set automatically. The micro-batch is the largest that fits (activation checkpointing if even
one window doesn't), and on one GPU a CUDA out-of-memory error lowers it and redoes the step. fp8 matmuls run on sm_89+
GPUs, and `torch.compile` is on. With several GPUs, DDP averages the gradients and the NorMuon work is split across the
GPUs, each matrix updated on one GPU and shared.

Measured on a laptop RTX 5060 (8 GB):

| Run | Notes/s | Micro-batch | Peak memory |
|---|---|---|---|
| small (108M), fp8 | 37,800 | 4, no checkpointing | 4.3 GB |
| small (108M), bf16 | 28,600 | 4, no checkpointing | 5.3 GB |
| musicar-L (464M) fine-tune, fp8 | 9,400 | 1, all blocks checkpointed | 6.7 GB |

## Fine-tuning

```bash
.venv/bin/python train.py configs/finetune.toml train_data='["data/stores/mydata_train"]'
.venv/bin/python train.py configs/finetune.toml init_ckpt=musicar-S-piano instruments=piano block_size=512 ...
```

The fine-tune keeps the checkpoint's architecture and weights and starts a new optimizer. Where the data needs more,
the model grows: BOS / EOS pitches for older checkpoints, an instrument head for a piano model on multi-instrument data
(it starts with no effect), and stretched positions for a longer context on learned-position models. The first
evaluation therefore shows the checkpoint's own loss on the new data. The default LR of 3e-4 is a starting point, not
tuned. In a 60-step check of musicar-S-piano on MAESTRO, which is close to its training data, the validation loss
stayed flat (6.430 -> 6.431).

## Generation

```bash
.venv/bin/python generate.py musicar-L --prompt seed.mid --prompt-notes 256 --new-notes 1000 --num-samples 4
.venv/bin/python generate.py runs/my_run --instruments 0,33,128 --keep-prompt --mp3
```

The defaults are temperature 0.9 and no top-p, the settings of the Hugging Face Space. On Alex's seed files,
temperature 0.85 with top-p 0.9 gave loops and copies of the prompt, and these settings didn't. `--instruments` limits the instruments the model may choose, and
`piano` plays everything on piano. The sampler is the research repo's, without its text and length controls: with the
same seed it gives the same notes. On the laptop, musicar-L writes 2 x 500 notes in 8 s including loading.

## Known limits

- Multi-GPU training is tested with 2 CPU processes (gloo), where it matches one process, but not yet on a multi-GPU
  machine. Multi-node runs are not covered.
- On several GPUs a CUDA out-of-memory error stops the run (the micro-batch probe leaves 25% of memory free there).
  Set `micro_batch` if it happens.
- Without a prompt, musicar-L opens on piano and stays there even with `--instruments 0,33,128`. The research sampler
  does the same. A prompt with the band works better.
- pretty_midi reads program changes per track, so a file that sets its instruments from a separate track comes out as
  piano. The released models' data has the same problem.
- musicar-L-caption (text input) and the research features around it (section captions, length control, retrieval)
  are not here.
- The fine-tune LR and the batch size above 108M are not tuned.

## License

MIT for the code. The released models and the datasets have their own licenses.
