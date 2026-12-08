"""MIDI <-> note tokens. One token = one note with all its attributes (a compound token):

    pitch       0..127 (128 = BOS, 129 = EOS: added around every piece by the data loader, never stored)
    velocity    32 bins of the MIDI velocity
    duration    note length on a 20 ms grid, 0..511 (10.22 s at most)
    delta_time  onset minus the previous note's onset, same grid, 0..511 (0 = same onset: chords)
    program     GM program 0..127, 128 = drums (multi-instrument stores only)

Notes are sorted by (onset, program, pitch). This is the tokenization of musicar-L / -S: stores built here are
byte-identical to the research repo's with both options below off (the default).

pedal=True (off by default): before quantizing, a note that is still held by the sustain pedal (CC64 >= 64) when its
key is released keeps sounding until the pedal comes up, or until the same pitch is struck again. Durations then
describe what is heard instead of key releases, which matters for pedalled piano performances.

absolute_time=True (off by default): delta_time is the difference of the quantized onsets instead of the quantized
difference of the onsets. musicar-L's rounding of every gap separately drifts on grid-aligned MIDI: at 120 BPM an
eighth note (0.25 s = 12.5 bins) becomes 12 bins and a quarter note stays 25, so runs of eighths come out 4% faster
than the quarter notes around them. With absolute_time every onset stays within 10 ms of its true time.
"""

import io
from pathlib import Path

import numpy as np
import pretty_midi

BOS_PITCH, EOS_PITCH = 128, 129
DRUM_PROGRAM = 128
N_PROGRAMS = 129                      # GM programs + drums
TIME_RESOLUTION = 0.02                # seconds per duration / delta_time bin
VELOCITY_BINS = 32
MAX_BIN = 511                         # duration and delta_time: 512 bins
TOKENIZER = 'musicar-v1'              # stored in every store's meta.json


def read_midi(midi):
    """PrettyMIDI from a path, bytes, a file-like object or a PrettyMIDI; None if it can't be parsed (crawled datasets
    always contain a few broken files)."""
    if isinstance(midi, pretty_midi.PrettyMIDI):
        return midi
    if isinstance(midi, (bytes, bytearray)):
        midi = io.BytesIO(midi)
    try:
        return pretty_midi.PrettyMIDI(str(midi) if isinstance(midi, (str, Path)) else midi)
    except Exception:
        return None


def quantize_time(seconds, max_bin=MAX_BIN):
    return min(max_bin, max(0, round(seconds / TIME_RESOLUTION)))


def quantize_velocity(velocity, bins=VELOCITY_BINS):
    return min(bins - 1, max(0, velocity * bins // 128))


def sustain_intervals(instrument, end_time):
    """[(down, up)] seconds of the sustain pedal (CC64 >= 64 = down) of one instrument; a pedal never released ends
    at end_time."""
    out, down = [], None
    for cc in sorted((c for c in instrument.control_changes if c.number == 64), key=lambda c: c.time):
        if cc.value >= 64 and down is None:
            down = cc.time
        elif cc.value < 64 and down is not None:
            out.append((down, cc.time))
            down = None
    if down is not None:
        out.append((down, max(end_time, down)))
    return out


def pedal_ends(instrument, end_time):
    """Note ends with the sustain pedal applied (one per note of instrument.notes, in that order): a note whose key
    is released while the pedal is down sounds until the pedal comes up, cut where the same pitch is struck again;
    never shorter than the key press."""
    pedal = sustain_intervals(instrument, end_time)
    ends = [n.end for n in instrument.notes]
    if not pedal:
        return ends
    downs = np.array([d for d, _ in pedal])
    for i, n in enumerate(instrument.notes):
        k = int(np.searchsorted(downs, n.end, side='right')) - 1
        if k >= 0 and pedal[k][0] <= n.end < pedal[k][1]:
            ends[i] = pedal[k][1]
    by_pitch = {}
    for i, n in enumerate(instrument.notes):
        by_pitch.setdefault(n.pitch, []).append(i)
    for idx in by_pitch.values():
        idx.sort(key=lambda i: instrument.notes[i].start)
        for a, b in zip(idx, idx[1:]):
            restrike = instrument.notes[b].start
            if ends[a] > restrike:
                ends[a] = max(instrument.notes[a].end, restrike)
    return ends


def note_tokens(notes, max_bin=MAX_BIN, absolute_time=False):
    """Sorted (onset s, pitch, velocity, length s) notes -> (n, 4) uint16 rows: pitch, velocity bin, duration bin,
    delta_time bin (0 for the first note)."""
    tokens = np.empty((len(notes), 4), dtype=np.uint16)
    prev = notes[0][0]
    grid = round(prev / TIME_RESOLUTION)  # absolute_time: the decoded onset so far, in bins
    for i, (start, pitch, velocity, length) in enumerate(notes):
        if absolute_time:
            dt = min(max_bin, max(0, round(start / TIME_RESOLUTION) - grid))
            grid += dt
        else:
            dt = quantize_time(max(0.0, start - prev), max_bin)
        tokens[i] = (pitch, quantize_velocity(velocity), quantize_time(max(0.0, length), max_bin), dt)
        prev = start
    return tokens


def tokenize(midi, multi=True, pedal=False, absolute_time=False):
    """MIDI (path, bytes or file-like) -> multi: ((n, 4) uint16 tokens, (n,) uint8 programs), every track incl.
    drums; piano (multi=False): (n, 4) tokens, the non-drum tracks merged into one piano stream. None if the file is
    empty or broken."""
    midi = read_midi(midi)
    if midi is None:
        return None
    end_time = midi.get_end_time()
    notes = []
    for inst in midi.instruments:
        if inst.is_drum and not multi:
            continue
        ends = pedal_ends(inst, end_time) if pedal and not inst.is_drum else [n.end for n in inst.notes]
        program = DRUM_PROGRAM if inst.is_drum else inst.program
        notes += [(n.start, program, n.pitch, n.velocity, e - n.start) for n, e in zip(inst.notes, ends)]
    if not notes:
        return None
    if multi:
        notes.sort(key=lambda n: n[:3])
        tokens = note_tokens([(s, p, v, d) for s, _, p, v, d in notes], absolute_time=absolute_time)
        return tokens, np.array([n[1] for n in notes], dtype=np.uint8)
    notes.sort(key=lambda n: (n[0], n[2]))
    return note_tokens([(s, p, v, d) for s, _, p, v, d in notes], absolute_time=absolute_time)


def note_events(pitch, velocity, duration, delta_time, programs=None, max_delta=None):
    """(onset s, program, pitch, length s, MIDI velocity) per note; BOS / EOS rows are skipped (no time)."""
    programs = programs if programs is not None else [0] * len(pitch)
    t = 0.0
    for p, v, d, dt, prog in zip(pitch, velocity, duration, delta_time, programs):
        if p >= BOS_PITCH:
            continue
        step = dt * TIME_RESOLUTION
        t += min(step, max_delta) if max_delta is not None else step
        length = 0.1 if prog == DRUM_PROGRAM else max(0.08, d * TIME_RESOLUTION)
        yield t, int(prog), int(p), length, min(127, int(v * 128 / VELOCITY_BINS) + 2)


def tokens_to_midi(pitch, velocity, duration, delta_time, programs=None, max_delta=None):
    """Token streams -> PrettyMIDI, one track per instrument (drums on channel 10 with a fixed short length: their
    durations are not trained)."""
    tracks = {}
    for onset, prog, p, length, vel in note_events(pitch, velocity, duration, delta_time, programs, max_delta):
        if prog not in tracks:
            drum = prog == DRUM_PROGRAM
            tracks[prog] = pretty_midi.Instrument(program=0 if drum else prog, is_drum=drum,
                                                  name='Drums' if drum else pretty_midi.program_to_instrument_name(prog))
        tracks[prog].notes.append(pretty_midi.Note(velocity=vel, pitch=p, start=onset, end=onset + length))
    midi = pretty_midi.PrettyMIDI()
    midi.instruments.extend(tracks[k] for k in sorted(tracks))
    return midi


def render_mp3(midi_path, soundfont='/usr/share/sounds/sf2/FluidR3_GM.sf2'):
    """midi_path -> the same name .mp3 with fluidsynth + ffmpeg (both optional: skipped with a note when missing)."""
    import shutil
    import subprocess
    import time
    midi_path = Path(midi_path)
    missing = [c for c in ('fluidsynth', 'ffmpeg') if not shutil.which(c)]
    if missing or not Path(soundfont).exists():
        print(f"MP3 skipped: {', '.join(missing) or soundfont} not found (apt install fluidsynth ffmpeg fluid-soundfont-gm)")
        return None
    # raw PCM with a size watchdog: fluidsynth's fast render can run on far past the end of a MIDI file
    seconds = pretty_midi.PrettyMIDI(str(midi_path)).get_end_time() + 3.0
    rate, raw = 44100, midi_path.with_suffix('.raw')
    limit = int(seconds * rate * 4)  # 2 channels x 2 bytes
    proc = subprocess.Popen(['fluidsynth', '-ni', '-r', str(rate), '-O', 's16', '-T', 'raw', '-F', str(raw), soundfont,
                             str(midi_path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    while proc.poll() is None:
        if raw.exists() and raw.stat().st_size >= limit:
            proc.kill()
            break
        time.sleep(0.05)
    proc.wait()
    mp3 = midi_path.with_suffix('.mp3')
    subprocess.run(['ffmpeg', '-y', '-f', 's16le', '-ar', str(rate), '-ac', '2', '-i', str(raw), '-t', f'{seconds:.2f}',
                    '-af', 'loudnorm=I=-16:TP=-1.5:LRA=11', '-q:a', '2', str(mp3)], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    raw.unlink()
    return mp3
