"""Token stores: every note of every file in one flat memory-mapped array, so datasets far larger than RAM work.

A store is a directory:
    tokens.u16    (notes, 4) uint16: pitch, velocity, duration, delta_time (musicar_train.tokenizer)
    programs.u8   (notes,) uint8 instrument per note (multi-instrument stores only; piano stores = program 0)
    offsets.npy   (files + 1,) int64: file i = rows offsets[i]:offsets[i + 1]
    meta.json     n_files, n_notes, programs, tokenizer settings; written last, so a store without it is incomplete
    files.csv     source, md5, notes per file (written by build_store)

The research repo's stores (musicar-L's training data, the census export) have the same layout and load as they are.
"""

import csv
import hashlib
import json
import os
import tarfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from musicar_train import tokenizer

MIDI_SUFFIXES = ('.mid', '.midi', '.kar')


class Store:
    """Read side of a store (memory maps open lazily, so a Dataset holding stores can go to DataLoader workers)."""

    def __init__(self, path):
        self.path = Path(path)
        meta_path = self.path / 'meta.json'
        if not meta_path.exists():
            raise FileNotFoundError(f"{self.path}: not a token store, or incomplete (no meta.json). Build one with "
                                    f"prepare.py or download one with fetch.py")
        self.meta = json.loads(meta_path.read_text())
        self.offsets = np.load(self.path / 'offsets.npy')
        self.lengths = np.diff(self.offsets)
        self.n_files, self.n_notes = len(self.lengths), int(self.offsets[-1])
        self.has_programs = (self.path / 'programs.u8').exists()
        self._tokens = self._programs = None

    @property
    def tokens(self):
        if self._tokens is None:
            self._tokens = np.memmap(self.path / 'tokens.u16', dtype=np.uint16, mode='r', shape=(self.n_notes, 4))
            if self.has_programs:
                self._programs = np.memmap(self.path / 'programs.u8', dtype=np.uint8, mode='r', shape=(self.n_notes,))
        return self._tokens

    def read(self, file_idx, a, b):
        """Notes a..b-1 of file file_idx: ((n, 4) int64 tokens, (n,) int64 programs, zeros for piano stores)."""
        start = int(self.offsets[file_idx])
        tok = np.asarray(self.tokens[start + a:start + b], dtype=np.int64)
        prog = np.asarray(self._programs[start + a:start + b], dtype=np.int64) if self.has_programs else \
            np.zeros(len(tok), np.int64)
        return tok, prog

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_tokens'] = state['_programs'] = None
        return state


# ----------------------------------------------------------------------------------------------- building stores

def midi_sources(source):
    """(name, path or bytes) of every MIDI file in a source: a directory (searched recursively), a .txt list of paths,
    a .tar / .tar.gz / .tgz / .zip archive (read without unpacking) or one MIDI file."""
    src = Path(source)
    if src.is_dir():
        for p in sorted(src.rglob('*')):
            if p.suffix.lower() in MIDI_SUFFIXES and p.is_file():
                yield str(p.relative_to(src)), p
    elif src.suffix == '.txt':
        for line in src.read_text().splitlines():
            if line.strip():
                yield line.strip(), Path(line.strip())
    elif src.name.endswith(('.tar', '.tar.gz', '.tgz')):
        with tarfile.open(src, 'r:*') as tar:
            for m in tar:
                if m.isfile() and Path(m.name).suffix.lower() in MIDI_SUFFIXES:
                    yield m.name, tar.extractfile(m).read()
    elif src.suffix == '.zip':
        with zipfile.ZipFile(src) as z:
            for name in sorted(z.namelist()):
                if Path(name).suffix.lower() in MIDI_SUFFIXES:
                    yield name, z.read(name)
    elif src.suffix.lower() in MIDI_SUFFIXES:
        yield src.name, src
    else:
        raise ValueError(f"{source}: expected a directory, a .txt list, a .tar(.gz) / .zip archive or a MIDI file")


def _tokenize_item(item, multi, pedal, prefix_notes, absolute_time=False):
    """Worker: (name, path or bytes) -> (name, tokens, programs, md5, prefix key) or (name, None, ...) if unusable."""
    name, data = item
    res = tokenizer.tokenize(data, multi=multi, pedal=pedal, absolute_time=absolute_time)
    if res is None:
        return name, None, None, None, None
    tokens, programs = res if multi else (res, None)
    h = hashlib.md5(tokens.tobytes())
    if programs is not None:
        h.update(programs.tobytes())
    # Alex's prefix dedup: the first prefix_notes pitches (pitched notes only, drums apart) as one key
    pitched = tokens[:, 0] if programs is None else tokens[programs != tokenizer.DRUM_PROGRAM, 0]
    prefix = hashlib.md5(pitched[:prefix_notes].tobytes()).hexdigest() if prefix_notes else None
    return name, tokens, programs, h.hexdigest(), prefix


class StoreWriter:
    """Streams files into a new store; meta.json is written by close(), last."""

    def __init__(self, path, multi, settings):
        self.path = Path(path)
        if (self.path / 'meta.json').exists():
            raise FileExistsError(f"{self.path} already exists (delete it to rebuild)")
        self.path.mkdir(parents=True, exist_ok=True)
        self.multi, self.settings = multi, settings
        self.f_tok = open(self.path / 'tokens.u16', 'wb')
        self.f_prog = open(self.path / 'programs.u8', 'wb') if multi else None
        self.offsets, self.rows, self.last = [0], [], None

    def add(self, name, tokens, programs, md5):
        self.f_tok.write(tokens.tobytes())
        if self.f_prog is not None:
            self.f_prog.write(programs.tobytes())
        self.offsets.append(self.offsets[-1] + len(tokens))
        self.rows.append((name, md5, len(tokens)))
        self.last = (name, tokens, programs, md5)

    def pop_last(self):
        """Take the last added file out again: (name, tokens, programs, md5)."""
        last, self.last = self.last, None
        self.offsets.pop()
        self.rows.pop()
        self.f_tok.truncate(self.offsets[-1] * 8)  # 4 x uint16 per note
        self.f_tok.seek(0, os.SEEK_END)
        if self.f_prog is not None:
            self.f_prog.truncate(self.offsets[-1])
            self.f_prog.seek(0, os.SEEK_END)
        return last

    def close(self):
        self.f_tok.close()
        if self.f_prog is not None:
            self.f_prog.close()
        np.save(self.path / 'offsets.npy', np.array(self.offsets, dtype=np.int64))
        with open(self.path / 'files.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['source', 'md5', 'notes'])
            w.writerows(self.rows)
        meta = dict(n_files=len(self.rows), n_notes=self.offsets[-1], programs=self.multi, **self.settings,
                    created=time.strftime('%Y-%m-%d %H:%M:%S'))
        (self.path / 'meta.json').write_text(json.dumps(meta, indent=1))
        return meta


def split_of(md5, val_permille):
    """'validation' for about val_permille / 1000 of the files (by content hash: stable across rebuilds)."""
    return 'validation' if int(md5[:8], 16) % 1000 < val_permille else 'train'


def _batches(items, n):
    batch = []
    for item in items:
        batch.append(item)
        if len(batch) == n:
            yield batch
            batch = []
    if batch:
        yield batch


def build_store(sources, out, multi=True, pedal=False, dedup='exact', prefix_notes=128, min_notes=64,
                val_permille=10, workers=None, limit=0, absolute_time=False):
    """MIDI sources -> stores <out>_train and <out>_validation. dedup: 'none' | 'exact' (same notes) | 'prefix' (also
    the same first prefix_notes pitches). Files with fewer than min_notes notes are dropped. limit > 0: only the first
    limit MIDI files of the sources (quick trials). A validation split left empty by the hash (small datasets) gets the
    last train file. Returns a report dict."""
    settings = dict(tokenizer=tokenizer.TOKENIZER, pedal=bool(pedal), absolute_time=bool(absolute_time),
                    time_resolution=tokenizer.TIME_RESOLUTION,
                    velocity_bins=tokenizer.VELOCITY_BINS, max_bin=tokenizer.MAX_BIN, dedup=dedup,
                    sources=[str(s) for s in sources])
    writers = {split: StoreWriter(f'{out}_{split}', multi, settings) for split in ('train', 'validation')}
    seen_exact, seen_prefix = set(), set()
    report = dict(files=0, broken=0, short=0, dup_exact=0, dup_prefix=0, kept_train=0, kept_validation=0,
                  notes_train=0, notes_validation=0)
    work = partial(_tokenize_item, multi=multi, pedal=pedal, prefix_notes=prefix_notes if dedup == 'prefix' else 0,
                   absolute_time=absolute_time)
    items = (item for s in sources for item in midi_sources(s))
    if limit:
        items = (item for _, item in zip(range(limit), items))
    workers = workers or min(32, os.cpu_count() or 1)
    t0 = time.time()
    with ProcessPoolExecutor(workers) as pool:
        # bounded batches: archives are read into memory one batch at a time
        results = (r for batch in _batches(items, workers * 128) for r in pool.map(work, batch, chunksize=16))
        for name, tokens, programs, md5, prefix in results:
            report['files'] += 1
            if report['files'] % 10000 == 0:
                print(f"  {report['files']:,} files ({time.time() - t0:.0f} s)", flush=True)
            if tokens is None:
                report['broken'] += 1
                continue
            if len(tokens) < min_notes:
                report['short'] += 1
                continue
            if dedup != 'none' and md5 in seen_exact:
                report['dup_exact'] += 1
                continue
            if dedup == 'prefix' and prefix in seen_prefix:
                report['dup_prefix'] += 1
                continue
            seen_exact.add(md5)
            if prefix is not None:
                seen_prefix.add(prefix)
            split = split_of(md5, val_permille)
            writers[split].add(name, tokens, programs, md5)
            report[f'kept_{split}'] += 1
            report[f'notes_{split}'] += len(tokens)
    train, val = writers['train'], writers['validation']
    if val_permille and not val.rows and len(train.rows) >= 2:
        val.add(*train.pop_last())
        report['kept_train'] -= 1
        report['kept_validation'] += 1
        report['notes_train'] -= val.offsets[-1]
        report['notes_validation'] += val.offsets[-1]
        print("note: the hash split left validation empty; it got the last train file")
    for split, w in writers.items():
        if not w.rows:
            print(f"note: no files went to {split}")
        w.close()
    report['seconds'] = round(time.time() - t0, 1)
    (Path(f'{out}_train') / 'prepare_report.json').write_text(json.dumps(report, indent=1))
    return report


def store_summary(path):
    s = Store(path)
    return (f"{s.path}: {s.n_files:,} files, {s.n_notes:,} notes"
            + (', multi-instrument' if s.has_programs else ', piano')
            + (', pedal applied' if s.meta.get('pedal') else '')
            + (', absolute time grid' if s.meta.get('absolute_time') else ''))

