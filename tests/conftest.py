import os
import random
import sys
from pathlib import Path

import pretty_midi
import pytest
import torch

os.environ.setdefault('HF_HUB_OFFLINE', '1')  # released models only from the local Hugging Face cache
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(4)


def random_midi(path, seed, n_notes=300, programs=(0,), drums=False, pedal=False):
    """A random MIDI file: n_notes notes spread over the given instruments (+ a drum track)."""
    rng = random.Random(seed)
    midi = pretty_midi.PrettyMIDI()
    tracks = [pretty_midi.Instrument(program=p) for p in programs]
    if drums:
        tracks.append(pretty_midi.Instrument(program=0, is_drum=True))
    t = 0.0
    for _ in range(n_notes):
        t += rng.choice([0.0, 0.0, 0.1, 0.25, 0.5])
        tr = rng.choice(tracks)
        pitch = rng.randint(36, 60) if tr.is_drum else rng.randint(30, 100)
        tr.notes.append(pretty_midi.Note(velocity=rng.randint(20, 120), pitch=pitch, start=t,
                                         end=t + rng.choice([0.05, 0.2, 0.6, 1.5])))
    if pedal:
        for k in range(int(t // 2)):
            tracks[0].control_changes += [pretty_midi.ControlChange(64, 100, 2.0 * k),
                                          pretty_midi.ControlChange(64, 0, 2.0 * k + 1.5)]
    midi.instruments.extend(tracks)
    midi.write(str(path))
    return path


@pytest.fixture(scope='session')
def midi_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp('midi')
    for i in range(24):
        random_midi(d / f'piece{i:02d}.mid', i, n_notes=200 + 37 * i, programs=(0, 33, 48)[:1 + i % 3],
                    drums=i % 4 == 0)
    return d


@pytest.fixture(scope='session')
def stores(midi_dir, tmp_path_factory):
    from musicar_train.store import build_store
    out = tmp_path_factory.mktemp('stores') / 'rand'
    build_store([midi_dir], out, workers=2, val_permille=200)
    return out
