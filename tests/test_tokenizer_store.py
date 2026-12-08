import numpy as np
import pretty_midi

from conftest import random_midi
from musicar_train import tokenizer
from musicar_train.store import Store, build_store


def test_tokenize_multi_and_piano(tmp_path):
    path = random_midi(tmp_path / 'a.mid', 1, n_notes=100, programs=(0, 33), drums=True)
    tokens, programs = tokenizer.tokenize(path, multi=True)
    assert tokens.dtype == np.uint16 and programs.dtype == np.uint8
    assert len(tokens) == len(programs) == 100
    assert set(programs.tolist()) <= {0, 33, 128}
    assert tokens[:, 0].max() < 128 and tokens[:, 1].max() < 32 and tokens[:, 2:].max() <= 511
    piano = tokenizer.tokenize(path, multi=False)
    assert len(piano) == (programs != 128).sum()


def onset_error(path, absolute_time):
    tokens, programs = tokenizer.tokenize(path, absolute_time=absolute_time)
    midi = tokenizer.tokens_to_midi(*tokens.T.astype(int), programs=programs)
    a = sorted(n.start for i in pretty_midi.PrettyMIDI(str(path)).instruments for n in i.notes)
    b = sorted(n.start for i in midi.instruments for n in i.notes)
    assert len(a) == len(b)
    grid0 = round(a[0] / 0.02) * 0.02  # the decoder starts at 0
    return max(abs((x - grid0) - y) for x, y in zip(a, b))


def test_roundtrip_times(tmp_path):
    path = random_midi(tmp_path / 'b.mid', 2, n_notes=200)  # gaps of 0.1 / 0.25 / 0.5 s
    assert onset_error(path, absolute_time=True) <= 0.0101
    assert onset_error(path, absolute_time=False) > 0.1  # 0.25 s -> 12 bins: the drift the option removes


def test_pedal_extends_notes(tmp_path):
    midi = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=0)
    inst.notes = [pretty_midi.Note(80, 60, 0.0, 0.3), pretty_midi.Note(80, 64, 0.5, 0.6),
                  pretty_midi.Note(80, 60, 1.0, 1.2), pretty_midi.Note(80, 67, 3.0, 3.2)]
    inst.control_changes = [pretty_midi.ControlChange(64, 127, 0.1), pretty_midi.ControlChange(64, 0, 2.0)]
    midi.instruments.append(inst)
    ends = tokenizer.pedal_ends(inst, midi.get_end_time())
    assert ends == [1.0, 2.0, 2.0, 3.2]  # held to the release, cut at the re-strike of 60, untouched after the pedal
    plain = tokenizer.tokenize(midi, multi=False)
    pedal = tokenizer.tokenize(midi, multi=False, pedal=True)
    assert (plain[:, [0, 1, 3]] == pedal[:, [0, 1, 3]]).all()
    assert pedal[1, 2] == round(1.5 / 0.02) and plain[1, 2] == round(0.1 / 0.02)


def test_build_store(tmp_path, midi_dir):
    # a duplicate and a short file are dropped
    (midi_dir.parent / 'extra').mkdir(exist_ok=True)
    src = midi_dir.parent / 'extra'
    (src / 'dup.mid').write_bytes((midi_dir / 'piece03.mid').read_bytes())
    random_midi(src / 'short.mid', 99, n_notes=10)
    report = build_store([midi_dir, src], tmp_path / 's', workers=2, val_permille=200)
    assert report['dup_exact'] == 1 and report['short'] == 1
    tr, va = Store(tmp_path / 's_train'), Store(tmp_path / 's_validation')
    assert tr.n_files + va.n_files == 24 and va.n_files >= 1
    assert tr.has_programs and tr.meta['tokenizer'] == tokenizer.TOKENIZER
    tok, prog = tr.read(0, 0, 5)
    assert tok.shape == (5, 4) and prog.shape == (5,)


def test_small_dataset_gets_validation(tmp_path, midi_dir):
    report = build_store([midi_dir / 'piece01.mid', midi_dir / 'piece02.mid'], tmp_path / 't', workers=1,
                         val_permille=1)
    assert report['kept_validation'] == 1 and report['kept_train'] == 1
    assert Store(tmp_path / 't_validation').n_files == 1 and Store(tmp_path / 't_train').n_files == 1


def test_limit(tmp_path, midi_dir):
    report = build_store([midi_dir], tmp_path / 'l', workers=1, limit=5)
    assert report['files'] == 5
