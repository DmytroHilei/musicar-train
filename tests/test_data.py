import numpy as np
import torch

from musicar_train.data import StepSampler, TrainWindows, ValWindows, epoch_plan, window_conditions


def covered_targets(plan, lengths, T):
    """Count how often every (file, row) target appears in the plan's windows (joins masked like the loader)."""
    seen = {}
    for w in plan['plan']:
        if w >= 0:
            f, v = plan['full_file'][w], plan['full_v'][w]
            for r in range(v + 1, v + T + 1):
                seen[(f, r)] = seen.get((f, r), 0) + 1
        else:
            start, end = plan['packed_start'][-1 - w], plan['packed_end'][-1 - w]
            ps = plan['piece_start']
            for j in np.flatnonzero((ps < end) & (ps + plan['piece_n'] > start)):
                f, a, n, s0 = plan['piece_file'][j], plan['piece_a'][j], plan['piece_n'][j], ps[j]
                for pos in range(max(start + 1, s0), min(end, s0 + n)):
                    if pos == s0 and not plan['piece_join'][j]:
                        continue
                    r = a + pos - s0
                    if r == 0:
                        continue  # a BOS is never a target
                    seen[(f, r)] = seen.get((f, r), 0) + 1
    return seen


def test_epoch_plan_covers_every_target_once():
    rng = np.random.default_rng(0)
    T = 16
    lengths = rng.integers(3, 80, size=40)
    plan = epoch_plan(lengths, T, seed=5, epochs=1)
    seen = covered_targets(plan, lengths, T)
    expected = {(f, r) for f, L in enumerate(lengths) for r in range(1, L)}
    assert set(seen) == expected
    assert set(seen.values()) == {1}


def test_epoch_plan_prefix_stable():
    lengths = np.arange(5, 200, 7)
    one, three = epoch_plan(lengths, 32, 9, 1), epoch_plan(lengths, 32, 9, 3)
    n = len(one['plan'])
    assert (three['plan'][:n] == one['plan']).all()
    assert three['epoch_end'][0] == n


def test_train_windows_deterministic(stores):
    path = str(stores) + '_train'
    a = TrainWindows([path], [], 64, 50, seed=3)
    b = TrainWindows([path], [], 64, 80, seed=3)  # a longer run starts with the same windows
    for g in (0, 7, 49):
        xa, ya, ka = a[g]
        xb, yb, kb = b[g]
        assert torch.equal(xa, xb) and torch.equal(ya, yb) and bool(ka) == bool(kb)
    x, y, _ = a[0]
    assert x.shape == (64, 5) and y.shape == (64, 5)
    valid = y[:-1, 0] >= 0
    assert torch.equal(x[1:, 0][valid], y[:-1, 0][valid])  # targets = the inputs shifted by one


def test_two_stores_mix(stores):
    path = str(stores) + '_train'
    ds = TrainWindows([path, path], [3, 1], 64, 400, seed=1)
    share = (ds.mix == 0).mean()
    assert 0.65 < share < 0.85


def test_step_sampler_partition():
    single = list(StepSampler(8, 40, micro=4, world=1))
    ranks = [list(StepSampler(8, 40, micro=2, world=2, rank=r)) for r in range(2)]
    assert sorted(ranks[0] + ranks[1]) == sorted(single)
    assert single[0] == 8


def test_val_windows(stores):
    val = ValWindows([str(stores) + '_validation'], 64, 10)
    assert 0 < len(val) <= 10
    x, y, keep = val[0]
    assert x[0, 0] == 128 and bool(keep)  # starts at the piece's BOS


def test_window_conditions():
    pitch = torch.tensor([[128, 60, 62, 64], [128, 40, 41, 129]])
    dt = torch.tensor([[0, 25, 25, 25], [0, 50, 50, 0]])
    prog = torch.tensor([[0, 0, 33, 128], [0, 5, 5, 0]])
    inst, dens = window_conditions(pitch, dt, prog, 129, 16, keep=torch.tensor([True, False]))
    assert inst[0, [0, 33, 128]].tolist() == [1, 1, 1] and inst[0].sum() == 3
    assert inst[1].sum() == 0 and dens[1] == 0 and dens[0] > 0
