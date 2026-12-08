"""Checks before a long run, on the training machine itself:

    .venv/bin/python cloud/preflight.py configs/xl_1b.toml [key=value ...] [--hours 100] [--price 2.5] [--smoke]

1. environment: GPUs, fp8 support, free disk for the checkpoints, the train / validation stores, Hub and wandb logins
2. speed: train.py's benchmark (bench_steps) with the real config on every GPU: notes/s, micro-batch, memory
3. length: hours (and cost with --price per GPU-hour) of the planned run; with --hours, the max_iters that fit
4. --smoke: 30 real steps into a scratch out_dir with an evaluation and a checkpoint, a stop by SIGTERM, and a
   resume to the end; the scratch out_dir is deleted afterwards
Nothing here touches the run's own out_dir.
"""

import argparse
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PY = str(ROOT / '.venv' / 'bin' / 'python') if (ROOT / '.venv' / 'bin' / 'python').exists() else sys.executable


def say(msg):
    print(f'[preflight {time.strftime("%T")}] {msg}', flush=True)


def fail(msg):
    say(f'FAILED: {msg}')
    sys.exit(1)


def torchrun(gpus, args, **kw):
    cmd = [PY, '-m', 'torch.distributed.run', '--standalone', f'--nproc_per_node={gpus}', 'train.py'] + args
    return subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **kw)


def environment(cfg, gpus):
    import torch
    from musicar_train.store import Store
    if not torch.cuda.is_available():
        fail('no CUDA GPU visible to torch')
    for i in range(gpus):
        p = torch.cuda.get_device_properties(i)
        say(f'cuda:{i} {p.name}, {p.total_memory / 2**30:.0f} GB, sm_{p.major}{p.minor}'
            + ('' if (p.major, p.minor) >= (8, 9) else ' (no fp8: bf16 training)'))
    for path in cfg.train_data + cfg.val_data:
        try:
            s = Store(path)
        except FileNotFoundError as e:
            fail(str(e))
        say(f'store {path}: {s.n_files:,} files, {s.n_notes:,} notes')
    n_params = 12 * cfg.n_layer * cfg.n_embd ** 2
    need = n_params * (4 + 2 + 8) * 1.2 / 1e9  # ckpt.pt (fp32 weights + optimizer) + model_bf16.pt, with margin
    free = shutil.disk_usage(ROOT).free / 1e9
    say(f'disk: {free:.0f} GB free, checkpoints need ~{need:.1f} GB (+ a copy while saving)')
    if free < 2 * need:
        fail('not enough free disk for checkpoints')
    if os.environ.get('HF_TOKEN'):
        from huggingface_hub import whoami
        say(f"Hugging Face: logged in as {whoami()['name']}")
    if cfg.wandb:
        if not os.environ.get('WANDB_API_KEY'):
            fail('wandb=true but no WANDB_API_KEY (cloud/secrets.env)')
        import wandb
        say(f'wandb: {wandb.login(anonymous="never", verify=True)}')


def bench(args, gpus, steps):
    p = torchrun(gpus, args + [f'bench_steps={steps}', 'out_dir="runs/_preflight_bench"'])
    lines = []
    for line in p.stdout:
        lines.append(line)
        if line.startswith(('batch ', 'model ', 'steps ', 'CUDA OOM')):
            say(line.strip())
    p.wait()
    m = next((re.findall(r'(\w+)=([\d.]+)', l) for l in lines if l.startswith('BENCH ')), None)
    if p.returncode or not m:
        print(''.join(lines[-30:]))
        fail(f'benchmark failed (exit {p.returncode})')
    shutil.rmtree(ROOT / 'runs' / '_preflight_bench', ignore_errors=True)
    return {k: float(v) for k, v in m}


def smoke(args, gpus):
    out = ROOT / 'runs' / '_preflight_smoke'
    shutil.rmtree(out, ignore_errors=True)
    common = args + [f'out_dir="{out}"', 'max_iters=30', 'eval_every=10', 'eval_windows=32', 'sample_at_end=true',
                     'wandb=false']
    say('smoke: 30 steps, a SIGTERM at step 5 (save and exit), then a resume to the end')
    p = torchrun(gpus, common, start_new_session=True)
    log = []
    for line in p.stdout:
        log.append(line)
        if line.startswith('step 5/'):  # the ranks are torchrun's children
            for child in subprocess.run(['pgrep', '-P', str(p.pid)], capture_output=True, text=True).stdout.split():
                os.kill(int(child), signal.SIGTERM)
            break
    rest, _ = p.communicate(timeout=600)
    log.append(rest)
    if 'stopped; the same command resumes' not in ''.join(log):
        print(''.join(log[-30:]))
        fail('the SIGTERM stop did not save and exit cleanly')
    p = torchrun(gpus, common)
    text, _ = p.communicate(timeout=1800)
    if p.returncode or 'resuming   at step' not in text or not (out / 'sample.mid').exists():
        print(text[-3000:])
        fail('the resume did not finish')
    say('smoke ok: evaluation, checkpoints, SIGTERM stop, resume, end sample')
    shutil.rmtree(out, ignore_errors=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('train_args', nargs='+', help='a config file and key=value overrides, as for train.py')
    p.add_argument('--gpus', type=int, default=0, help='GPUs to use (default: all)')
    p.add_argument('--steps', type=int, default=10, help='timed benchmark steps')
    p.add_argument('--hours', type=float, default=0, help='GPU-time budget: print the max_iters that fit')
    p.add_argument('--price', type=float, default=0, help='price per GPU-hour, for the cost estimate')
    p.add_argument('--smoke', action='store_true', help='also run the 30-step smoke test (~5-10 min)')
    args = p.parse_args()
    from musicar_train.config import load_config
    sys.path.insert(0, str(ROOT / 'cloud'))
    from sync import load_secrets
    load_secrets()
    cfg = load_config(args.train_args)
    import torch
    gpus = args.gpus or torch.cuda.device_count()
    environment(cfg, gpus)
    b = bench(args.train_args, gpus, args.steps)
    hours = b['hours'] * 1.03  # + evaluations and checkpoint saves
    say(f"speed: {b['notes_per_s']:,.0f} notes/s on {gpus} GPU(s), {b['step_ms'] / 1000:.2f} s/step, micro-batch "
        f"{b['micro_batch']:.0f}, act_ckpt {b['act_ckpt']:.0f}, fp8 {'on' if b['fp8'] else 'off'}, "
        f"peak {b['peak_gb']:.1f} GB per GPU")
    say(f"planned run: {b['max_iters']:,.0f} steps = {hours:.1f} h"
        + (f" = {hours * gpus * args.price:,.0f} at {args.price:g} per GPU-hour" if args.price else ''))
    if args.hours:
        fit = int(args.hours / 1.03 * 3600 / (b['step_ms'] / 1000))
        say(f'{args.hours:g} h fit max_iters={fit:,} ({fit * cfg.batch_notes / 1e9:.2f}B notes)')
    if args.smoke:
        smoke(args.train_args, gpus)
    say('PREFLIGHT OK. Start: cloud/launch.sh ' + ' '.join(args.train_args))


if __name__ == '__main__':
    main()
