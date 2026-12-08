"""Training on the CPU with a tiny model: a run, resume equality, 2-process DDP equality, fine-tuning."""

import json
import os
import subprocess
import sys

import torch

from conftest import ROOT


def args_for(stores, out, **over):
    a = dict(train_data=f'["{stores}_train"]', size='""', n_layer=2, n_embd=64, n_head=2, block_size=64,
             batch_notes=256, max_iters=6, eval_every=3, eval_windows=8, device='cpu', num_workers=0,
             sample_at_end='false', out_dir=f'"{out}"', warmup_iters=2)
    a.update(over)
    return [f'{k}={v}' for k, v in a.items()]


def run_train(args, world=1):
    env = dict(os.environ, OMP_NUM_THREADS='2', PYTHONPATH=str(ROOT))
    if world == 1:
        cmd = [sys.executable, str(ROOT / 'train.py')] + args
    else:
        cmd = [sys.executable, '-m', 'torch.distributed.run', '--standalone', f'--nproc_per_node={world}',
               str(ROOT / 'train.py')] + args
    p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    return p.returncode, p.stdout + p.stderr


def weights(out):
    return torch.load(out / 'ckpt.pt', map_location='cpu', weights_only=True)['model']


def test_run_and_resume_equal(stores, tmp_path):
    code, log = run_train(args_for(stores, tmp_path / 'a', sample_at_end='true'))
    assert code == 0, log
    assert (tmp_path / 'a' / 'model_bf16.pt').exists() and (tmp_path / 'a' / 'sample.mid').exists()
    progress = json.loads((tmp_path / 'a' / 'progress.json').read_text())
    assert progress['done'] and progress['iter'] == 6
    # the same run stopped after every step by max_minutes and resumed by the same command
    b = args_for(stores, tmp_path / 'b', max_minutes=1e-9)
    for i in range(10):
        code, log = run_train(b)
        assert code == 0, log
        if json.loads((tmp_path / 'b' / 'progress.json').read_text()).get('done'):
            break
    assert i == 5, i  # one step per launch
    wa, wb = weights(tmp_path / 'a'), weights(tmp_path / 'b')
    for k in wa:
        assert torch.equal(wa[k], wb[k]), k


def test_ddp_matches_one_process(stores, tmp_path):
    # 2 windows per step: 2 GPUs x micro 1, or 1 GPU x micro 1 x accumulation 2 (the same per-window loss means)
    common = dict(batch_notes=128, micro_batch=1, max_iters=4)
    code, log = run_train(args_for(stores, tmp_path / 'one', **common))
    assert code == 0, log
    code, log = run_train(args_for(stores, tmp_path / 'two', **common), world=2)
    assert code == 0, log
    w1, w2 = weights(tmp_path / 'one'), weights(tmp_path / 'two')
    for k in w1:
        assert torch.allclose(w1[k], w2[k], atol=2e-5, rtol=1e-4), (k, (w1[k] - w2[k]).abs().max())
    # the 2-process checkpoint resumes on 1 process
    code, log = run_train(args_for(stores, tmp_path / 'two', **dict(common, max_iters=6)))
    assert code == 0 and 'resuming   at step 4' in log, log


def test_finetune_from_run(stores, tmp_path):
    code, log = run_train(args_for(stores, tmp_path / 'base', instruments='"piano"'))
    assert code != 0 and 'multi-instrument store' in log  # a piano model refuses drums-and-programs data
    code, log = run_train(args_for(stores, tmp_path / 'base'))
    assert code == 0, log
    code, log = run_train(args_for(stores, tmp_path / 'ft', init_from='"finetune"',
                                   init_ckpt=f'"{tmp_path / "base"}"', learning_rate=3e-4, max_iters=3))
    assert code == 0 and 'fine-tune of' in log, log
    base = json.loads((tmp_path / 'base' / 'progress.json').read_text())['best_val_loss']
    first_eval = next(line for line in log.splitlines() if line.startswith('eval 0:'))
    assert abs(float(first_eval.split()[3]) - base) < 1e-3  # the fine-tune starts where the base ended


def test_bench_line(stores, tmp_path):
    code, log = run_train(args_for(stores, tmp_path / 'bench', bench_steps=2))
    assert code == 0 and 'BENCH notes_per_s=' in log, log
    assert not (tmp_path / 'bench' / 'ckpt.pt').exists()
