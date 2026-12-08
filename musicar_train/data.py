"""Training and validation windows from token stores.

Every file is read as [BOS] + notes + [EOS]. A window is block_size + 1 rows; the model sees rows 0..T-1 and
predicts rows 1..T.

Training (TrainWindows): an epoch plan per store. In each epoch every note of every kept file is a target exactly
once: long files are tiled with stride block_size from a random phase (from note 0 for a share phase0), and their heads
and tails plus all short files are shuffled and packed into further windows (a BOS marks each new piece; the target
at a join is masked unless an EOS is followed by a BOS). Windows of an epoch come in random order. With several stores,
each step draws stores by train_weights and walks through each store's own plan, so a store's passes follow its
weight. Window g is fully determined by (seed, g): the same windows in the same order after a resume, on any number
of GPUs. (Even epochs instead of random windows: 0.4x the repeated-data penalty in the scaling study.)

Augmentation per window: transposition within aug_transpose (pitched notes only, kept inside 0..127), optional time
stretch, and the 'none' draw of the window conditions; all from (seed, g).
"""

import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, Sampler

from musicar_train.store import Store
from musicar_train.tokenizer import BOS_PITCH, DRUM_PROGRAM, EOS_PITCH, TIME_RESOLUTION


def density_level(notes_per_s, n_density=16):
    """Notes per second -> level 1..n_density-1 (two per octave from 0.5 to 64 notes/s; 0 = none)."""
    nps = torch.as_tensor(notes_per_s, dtype=torch.float32)
    return (1 + (2 * torch.log2(nps.clamp(min=1e-3)) + 2).floor().clamp(0, n_density - 2)).long()


def window_conditions(pitch, delta_time, program, n_programs, n_density, keep=None):
    """Conditions of whole windows (B, T): instrument multi-hot (B, n_programs) and density level (B,), from the
    notes themselves (BOS / EOS rows left out). keep: (B,) bool, False = this row gets 'none' (zeros / level 0)."""
    real = pitch < BOS_PITCH
    inst = torch.zeros(pitch.size(0), max(n_programs, 1), device=pitch.device)
    if program is not None and n_programs:
        inst.scatter_add_(1, program.masked_fill(~real, 0), real.float()).clamp_(max=1.0)
    else:
        inst[:, 0] = 1.0
    n = real.sum(1).float()
    secs = (delta_time * real).sum(1).float() * TIME_RESOLUTION
    density = density_level(n / secs.clamp(min=0.5), n_density).to(pitch.device) if n_density else \
        torch.zeros(pitch.size(0), dtype=torch.long, device=pitch.device)
    if keep is not None:
        inst = inst * keep[:, None]
        density = density * keep
    return inst[:, :n_programs] if n_programs else inst[:, :0], density


def epoch_plan(lengths, T, seed, epochs=1, phase0=0.05):
    """A fixed window plan over files of virtual lengths `lengths` (BOS + notes + EOS) for windows of T + 1 rows
    (the research repo's one_pass_plan). Per epoch e (rng from (seed, e), so a plan of more epochs starts with the
    plan of fewer): a file of >= T + 1 rows is tiled with stride T from a random phase phi (0 for a share phase0; at
    most L - 1 - T); its head (rows 0..phi), its tail and every shorter file are pieces, shuffled and concatenated
    into one stream cut into windows of T + 1 rows with stride T. Every target row (all but BOS) is covered once per
    epoch. A piece's first row is a join target, kept only after an EOS when the piece starts with a BOS. Returns
    arrays: plan (window ids, >= 0 tiled, < 0 packed -1 - k), full_file / full_v, piece_file / piece_a / piece_n /
    piece_start / piece_join, packed_start / packed_end, epoch_end (plan length at the end of each epoch)."""
    L = np.asarray(lengths, np.int64)
    nf = len(L)
    out = {k: [] for k in ('plan', 'full_file', 'full_v', 'piece_file', 'piece_a', 'piece_n', 'piece_start',
                           'piece_join', 'packed_start', 'packed_end')}
    n_full = n_packed = base = 0
    epoch_end = []
    for e in range(epochs):
        rng = np.random.default_rng([seed, e])
        u, zero = rng.random(nf), rng.random(nf) < phase0
        long = L >= T + 1
        top = np.minimum(T - 1, L - 1 - T)
        phi = np.where(long & ~zero, (u * (top + 1)).astype(np.int64), 0)
        m = np.where(long, (L - 1 - phi) // T, 0)
        ff = np.repeat(np.arange(nf), m)
        fv = phi[ff] + (np.arange(len(ff)) - np.repeat(np.cumsum(m) - m, m)) * T
        heads = np.flatnonzero(long & (phi >= 1))
        tail_a = phi + m * T
        tails = np.flatnonzero(long & (L - tail_a >= 2))
        shorts = np.flatnonzero(~long)
        pf = np.concatenate([heads, tails, shorts])
        pa = np.concatenate([np.zeros(len(heads), np.int64), tail_a[tails], np.zeros(len(shorts), np.int64)])
        pn = np.concatenate([phi[heads] + 1, L[tails] - tail_a[tails], L[shorts]])
        order = rng.permutation(len(pf))
        pf, pa, pn = pf[order], pa[order], pn[order]
        join = np.ones(len(pf), bool)
        join[1:] = (pa[:-1] + pn[:-1] == L[pf[:-1]]) & (pa[1:] == 0)
        s_len = int(pn.sum())
        n_pk = -(-(s_len - 1) // T) if s_len > 1 else 0
        pk = base + np.arange(n_pk, dtype=np.int64) * T
        ids = np.concatenate([n_full + np.arange(len(ff)), -1 - (n_packed + np.arange(n_pk))])
        for k, v in (('plan', ids[rng.permutation(len(ids))]), ('full_file', ff), ('full_v', fv), ('piece_file', pf),
                     ('piece_a', pa), ('piece_n', pn), ('piece_start', base + np.cumsum(pn) - pn), ('piece_join', join),
                     ('packed_start', pk), ('packed_end', np.minimum(pk + T + 1, base + s_len))):
            out[k].append(v)
        n_full, n_packed, base = n_full + len(ff), n_packed + n_pk, base + s_len
        epoch_end.append(n_full + n_packed)
    plan = {k: np.concatenate(v).astype(bool if k == 'piece_join' else np.int64) for k, v in out.items()}
    plan['epoch_end'] = np.array(epoch_end, np.int64)
    return plan


class StoreFiles:
    """The kept files of one store and their virtual reads ([BOS] + notes + [EOS])."""

    def __init__(self, path, min_notes, programs):
        self.store = Store(path)
        if self.store.has_programs and not programs:
            raise ValueError(f"{path} is a multi-instrument store (drums would be read as pitched notes): set "
                             f"instruments='multi'")
        self.files = np.flatnonzero(self.store.lengths >= min_notes)
        self.lengths = self.store.lengths[self.files] + 2  # virtual: + BOS + EOS
        self.programs = programs

    def read(self, f, v, rows):
        """`rows` rows of kept file f's virtual sequence from row v: (rows', 4) tokens, (rows',) programs."""
        n = int(self.lengths[f]) - 2
        lo, hi = v - 1, v - 1 + rows
        tok, prog = self.store.read(int(self.files[f]), max(lo, 0), min(hi, n))
        if lo < 0:
            tok, prog = np.concatenate([[[BOS_PITCH, 0, 0, 0]], tok]), np.concatenate([[0], prog])
        if hi > n:
            tok, prog = np.concatenate([tok, [[EOS_PITCH, 0, 0, 0]]]), np.concatenate([prog, [0]])
        return torch.from_numpy(tok.astype(np.int64)), torch.from_numpy(prog.astype(np.int64))


def _streams(rows, program, T, programs, masked=()):
    """(T + 1) rows -> x (T, S), y (T, S) with S = 4 (+ program); drums: duration 0 in x, masked in y; rows past the
    end padded and masked; `masked`: positions of y to mask (joins between packed pieces)."""
    pitch, velocity, duration, delta_time = rows.unbind(1)
    drums = program == DRUM_PROGRAM
    duration = torch.where(drums, 0, duration)
    streams = [pitch, velocity, duration, delta_time] + ([program] if programs else [])
    n = len(pitch)
    s = torch.stack(streams, 1)
    if n < T + 1:
        s = F.pad(s, (0, 0, 0, T + 1 - n))
        drums = F.pad(drums, (0, T + 1 - n))
    x, y = s[:-1], s[1:].clone()
    y[:, 2] = torch.where(drums[1:], -1, y[:, 2])  # no duration loss on drum notes
    keep = torch.arange(T) < n - 1
    if masked:
        keep[list(masked)] = False
    y[~keep] = -1
    return x, y


def store_sizes(stores, block_size, seed=1337, min_notes=64, phase0=0.05, programs=True):
    """Per train store: kept files, notes, and windows in one epoch of its plan."""
    out = []
    for i, path in enumerate(stores):
        s = StoreFiles(path, min_notes, programs)
        if not len(s.files):
            raise ValueError(f"{path}: no file with at least {min_notes} notes")
        windows = len(epoch_plan(s.lengths, block_size, seed + 1000 * i, 1, phase0)['plan'])
        out.append(dict(path=str(path), files=len(s.files), notes=int(s.lengths.sum() - 2 * len(s.lengths)),
                        windows=max(1, windows)))
    return out


class TrainWindows(Dataset):
    """Item g (a global window index) -> (x (T, S), y (T, S), keep_cond bool)."""

    def __init__(self, stores, weights, block_size, total_windows, seed=1337, programs=True, min_notes=64,
                 phase0=0.05, aug_transpose=(-5, 5), aug_tempo=0.0, cond_dropout=0.15):
        self.T, self.seed, self.programs = block_size, seed, programs
        self.aug_transpose, self.aug_tempo, self.cond_dropout = tuple(aug_transpose), aug_tempo, cond_dropout
        self.stores = [StoreFiles(s, min_notes, programs) for s in stores]
        for s, path in zip(self.stores, stores):
            if not len(s.files):
                raise ValueError(f"{path}: no file with at least {min_notes} notes")
        sizes = np.array([s.lengths.sum() - 2 * len(s.lengths) for s in self.stores], np.float64)
        self.notes_per_store = sizes
        w = np.asarray(weights if weights else sizes, np.float64)
        self.weights = w / w.sum()
        self.total = int(total_windows)
        # which store each window comes from, and its index in that store's plan
        if len(self.stores) == 1:
            self.mix = None
            counts = [self.total]
        else:
            self.mix = np.random.default_rng([seed, 7]).choice(len(self.stores), size=self.total, p=self.weights)
            self.mix = self.mix.astype(np.int8)
            self.local = np.zeros(self.total, np.int64)
            counts = []
            for i in range(len(self.stores)):
                idx = np.flatnonzero(self.mix == i)
                self.local[idx] = np.arange(len(idx))
                counts.append(len(idx))
        self.plans, self.passes = [], []
        for i, s in enumerate(self.stores):
            one = epoch_plan(s.lengths, self.T, seed + 1000 * i, 1, phase0)
            per_epoch = max(1, len(one['plan']))
            epochs = max(1, -(-counts[i] // per_epoch) + 1)
            plan = one if epochs == 1 else epoch_plan(s.lengths, self.T, seed + 1000 * i, epochs, phase0)
            assert len(plan['plan']) >= counts[i], (len(plan['plan']), counts[i])
            self.plans.append(plan)
            self.passes.append(counts[i] / per_epoch)

    def __len__(self):
        return self.total

    def _rows(self, s, k):
        """Window k of store s's plan: (rows, programs, masked join positions)."""
        P, st, T = self.plans[s], self.stores[s], self.T
        w = int(P['plan'][k])
        if w >= 0:
            rows, prog = st.read(int(P['full_file'][w]), int(P['full_v'][w]), T + 1)
            return rows, prog, []
        start, end = int(P['packed_start'][-1 - w]), int(P['packed_end'][-1 - w])
        ps = P['piece_start']
        j = int(np.searchsorted(ps, start, side='right')) - 1
        parts, masked = [], []
        while j < len(ps) and ps[j] < end:
            f, a, n, s0 = int(P['piece_file'][j]), int(P['piece_a'][j]), int(P['piece_n'][j]), int(ps[j])
            lo, hi = max(start, s0), min(end, s0 + n)
            r, p = st.read(f, a + lo - s0, hi - lo)
            parts.append((r, p))
            if s0 > start and not P['piece_join'][j]:
                masked.append(s0 - start - 1)
            j += 1
        return torch.cat([r for r, _ in parts]), torch.cat([p for _, p in parts]), masked

    @staticmethod
    def _stretch(bins, s, gen):
        scaled = bins.double() * s
        low = scaled.floor()
        return (low + (torch.rand(scaled.shape, generator=gen, dtype=torch.float64) < scaled - low)).long().clamp(max=511)

    def __getitem__(self, g):
        s = 0 if self.mix is None else int(self.mix[g])
        k = g if self.mix is None else int(self.local[g])
        rows, prog, masked = self._rows(s, k)
        rng = random.Random(self.seed * 1_000_003 + g)
        pitched = (rows[:, 0] < BOS_PITCH) & (prog != DRUM_PROGRAM)
        if pitched.any() and self.aug_transpose != (0, 0):
            lo, hi = int(rows[pitched, 0].min()), int(rows[pitched, 0].max())
            shift = rng.randint(max(self.aug_transpose[0], -lo), min(self.aug_transpose[1], 127 - hi))
            rows[:, 0] = torch.where(pitched, rows[:, 0] + shift, rows[:, 0])
        if self.aug_tempo:
            gen = torch.Generator().manual_seed(self.seed * 1_000_003 + g)
            f = (1 + self.aug_tempo) ** rng.uniform(-1, 1)
            rows[:, 2] = self._stretch(rows[:, 2], f, gen)
            rows[:, 3] = self._stretch(rows[:, 3], f, gen)
        keep = rng.random() >= self.cond_dropout
        x, y = _streams(rows, prog, self.T, self.programs, masked)
        return x, y, torch.tensor(keep)


class ValWindows(Dataset):
    """Fixed validation windows: every file longer than the context in non-overlapping windows (short files too, as
    one padded window, with short_files), evenly thinned to max_windows; the same in every run."""

    def __init__(self, stores, block_size, max_windows, programs=True, min_notes=64, short_files=False):
        self.T, self.programs = block_size, programs
        self.stores = [StoreFiles(s, min_notes, programs) for s in stores]
        wins = []
        for i, s in enumerate(self.stores):
            for f, n in enumerate(s.lengths):
                if n > block_size:
                    wins += [(i, f, v) for v in range(0, int(n) - block_size, block_size)]
                elif short_files:
                    wins.append((i, f, 0))
        if not wins and not short_files:
            print("note: no validation file is longer than the context; using the short files, padded")
            return self.__init__(stores, block_size, max_windows, programs, min_notes, short_files=True)
        if not wins:
            raise ValueError(f"no validation windows in {stores}")
        if len(wins) > max_windows:
            step = len(wins) / max_windows
            wins = [wins[int(i * step)] for i in range(max_windows)]
        self.windows = wins

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, i):
        s, f, v = self.windows[i]
        rows, prog = self.stores[s].read(f, v, self.T + 1)
        x, y = _streams(rows, prog, self.T, self.programs)
        return x, y, torch.tensor(True)


class StepSampler(Sampler):
    """Global window indices for one rank: micro-step m takes windows start + m * W .. + W (W = world x micro), of
    which this rank reads its own micro. One optimizer step = accumulation micro-steps = batch windows, so a resume
    at step i starts at window i x batch on any number of GPUs."""

    def __init__(self, start, total, micro, world=1, rank=0):
        self.start, self.total, self.micro, self.world, self.rank = start, total, micro, world, rank

    def __iter__(self):
        w = self.world * self.micro
        for base in range(self.start, self.total - w + 1, w):
            yield from range(base + self.rank * self.micro, base + (self.rank + 1) * self.micro)

    def __len__(self):
        return max(0, (self.total - self.start) // (self.world * self.micro)) * self.micro
