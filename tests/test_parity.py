"""Parity with the research repo (github.com/DmytroHilei/Music_generative_model): same tokens, same plan, same
optimizer step, same losses from the released weights. Skipped when the research repo isn't next to this one
(set MUSICAR_RESEARCH=<path> to point at it)."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from conftest import ROOT

RESEARCH = Path(os.environ.get('MUSICAR_RESEARCH', ROOT.parent / 'MusicAutoregresiveModel'))
pytestmark = pytest.mark.skipif(not (RESEARCH / 'musicar' / 'model' / 'gpt.py').exists(),
                                reason='research repo not found')


@pytest.fixture(scope='module')
def research():
    sys.path.insert(0, str(RESEARCH))
    import musicar.data.loader as loader
    import musicar.model.checkpoint as checkpoint
    import musicar.training.optim as optim
    yield loader, checkpoint, optim
    sys.path.remove(str(RESEARCH))


def maestro_files(n):
    d = RESEARCH / 'data' / 'maestro-v3.0.0'
    files = sorted(d.rglob('*.midi'))[:n] if d.exists() else []
    if not files:
        pytest.skip('no MAESTRO files in the research repo')
    return files


def test_tokens_identical(research, midi_dir):
    loader = research[0]
    from musicar_train.tokenizer import tokenize
    for path in maestro_files(12):
        assert np.array_equal(tokenize(path, multi=False), loader.tokenize_midi(str(path)))
    for path in sorted(midi_dir.glob('*.mid')):  # multi-instrument, with drums
        a, b = tokenize(path, multi=True), loader.tokenize_tracks(str(path))
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_epoch_plan_identical(research):
    loader = research[0]
    from musicar_train.data import epoch_plan
    lengths = np.random.default_rng(1).integers(3, 5000, size=500)
    ours, theirs = epoch_plan(lengths, 2048, 7, 3), loader.one_pass_plan(lengths, 2048, 7, 3)
    for k, v in ours.items():
        if k in theirs:
            assert np.array_equal(v, theirs[k]), k


@pytest.mark.parametrize('normuon', [True, False])
def test_muon_step_identical(research, normuon):
    optim = research[2]
    from musicar_train.optim import Muon
    torch.manual_seed(0)
    ps = [torch.nn.Parameter(torch.randn(48, 32)) for _ in range(3)] + [torch.nn.Parameter(torch.randn(32, 96))]
    qs = [torch.nn.Parameter(p.detach().clone()) for p in ps]
    a = Muon(ps, lr=1e-2, weight_decay=0.1, normuon=normuon, momentum_dtype=torch.bfloat16)
    b = optim.Muon(qs, lr=1e-2, weight_decay=0.1, normuon=normuon, momentum_dtype=torch.bfloat16)
    for step in range(3):
        g = [torch.randn_like(p) for p in ps]
        for p, q, gi in zip(ps, qs, g):
            p.grad, q.grad = gi.clone(), gi.clone()
        a.step()
        b.step()
    for p, q in zip(ps, qs):
        assert torch.allclose(p, q, atol=1e-6), (p - q).abs().max()


@pytest.mark.parametrize('name', ['musicar-L', 'musicar-S-piano'])
def test_released_model_losses_identical(research, name):
    checkpoint = research[1]
    from musicar_train import checkpoint as ck
    try:
        path = ck.resolve(name)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f'{name} not available offline: {e}')
    ours, _ = ck.load_model(path)
    theirs = checkpoint.load_model(str(path))
    theirs = theirs[0] if isinstance(theirs, tuple) else theirs
    theirs.eval()
    cfg = ours.config
    from musicar_train.data import window_conditions
    from musicar_train.tokenizer import BOS_PITCH, tokenize
    multi = bool(cfg.n_programs)
    out = tokenize(maestro_files(1)[0], multi=multi)
    tok, prog = (out[0], out[1]) if multi else (out, None)
    T = 256
    lead = [[BOS_PITCH, 0, 0, 0]] if cfg.pitch_size > BOS_PITCH else np.zeros((0, 4), np.int64)  # S-piano: no BOS
    tok = torch.as_tensor(np.concatenate([lead, tok[:T]]), dtype=torch.long)[None]
    streams = [tok[:, :-1, j] for j in range(4)]
    targets = [tok[:, 1:, j] for j in range(4)]
    kw = {}
    if multi:
        p = torch.as_tensor(np.concatenate([[0] * len(lead), prog[:T]]), dtype=torch.long)[None]
        kw['program'] = p[:, :-1]
        targets.append(p[:, 1:])
        if cfg.cond_inst or cfg.n_density:
            kw['cond'] = window_conditions(streams[0], streams[3], kw['program'], cfg.n_programs, cfg.n_density)
    with torch.no_grad():
        pa, la = ours(*streams, targets=targets, **kw)
        pb, lb = theirs(*streams, targets=targets, **kw)
    for k in pa:
        assert torch.allclose(pa[k], pb[k], atol=1e-4), (k, pa[k], pb[k])


@pytest.mark.parametrize('name', ['musicar-S-piano', 'musicar-L'])
def test_sampling_identical(research, name):
    """The same seed gives the same notes as the research sampler (CPU, eager)."""
    checkpoint = research[1]
    from musicar.generation.sampling import generate as research_generate
    from musicar_train import checkpoint as ck
    from musicar_train.sampling import generate, prompt_rows
    try:
        path = ck.resolve(name)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f'{name} not available offline: {e}')
    ours, _ = ck.load_model(path)
    theirs = checkpoint.load_model(str(path))
    theirs = (theirs[0] if isinstance(theirs, tuple) else theirs).eval()
    streams, programs, cond = prompt_rows(ours, maestro_files(2)[1], 48, rows=2)
    torch.manual_seed(5)
    a = generate(ours, streams, 40, programs=programs, cond=cond, temperature=0.9, top_p=0.9,
                 program=None if ours.config.n_programs else 0)
    torch.manual_seed(5)
    b = research_generate(theirs, *streams, 40, temperature=0.9, top_p=0.9, programs=programs, cond=cond,
                          program=None if ours.config.n_programs else 0, return_programs=True)
    for x, y in zip(a[:4], b[:4]):
        assert torch.equal(x, y)
    if ours.config.n_programs:
        assert torch.equal(a[4], b[4])
