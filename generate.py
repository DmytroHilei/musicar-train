"""Generate MIDI with a trained model.

    python generate.py runs/my_run                                   # best weights of a run, from scratch
    python generate.py runs/my_run --prompt seed.mid --prompt-notes 256 --new-notes 1000 --num-samples 4
    python generate.py musicar-L --prompt seed.mid --instruments 0,33,128     # a released model from the Hub
    python generate.py musicar-S-piano --prompt seed.mid --keep-prompt --mp3

Writes <out>.mid (and <out>_<i>.mid with several samples); --mp3 also renders them with fluidsynth + ffmpeg.
"""

import argparse
from pathlib import Path

import torch

from musicar_train.checkpoint import load_model
from musicar_train.sampling import generate, parse_programs, piece_end, prompt_rows, row_to_midi
from musicar_train.tokenizer import BOS_PITCH, render_mp3


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('model', help="a run directory, a checkpoint file, or a Hub model: musicar-L, musicar-S, "
                                 "musicar-S-piano or user/repo")
    p.add_argument('--prompt', default=None, help='MIDI file whose opening the model continues (default: none)')
    p.add_argument('--prompt-notes', type=int, default=64, help='notes of the prompt to use')
    p.add_argument('--new-notes', type=int, default=1000, help='notes to generate at most (fewer if the piece ends)')
    p.add_argument('--num-samples', type=int, default=1, help='pieces to generate (one batch)')
    p.add_argument('--temperature', type=float, default=0.9)
    p.add_argument('--top-p', type=float, default=1.0, help='nucleus sampling, like 0.9 (1 = off)')
    p.add_argument('--top-k', type=int, default=None)
    p.add_argument('--min-p', type=float, default=None, help='drop values below this share of the most likely one')
    p.add_argument('--instruments', default='sample',
                   help="multi-instrument models: 'sample' = the model picks the instrument of every note, 'piano' "
                        "= all piano, or allowed GM programs like '0,33,128' (128 = drums)")
    p.add_argument('--instrument-temperature', type=float, default=None,
                   help='temperature of the instrument choice only (lower = fewer switches to new instruments)')
    p.add_argument('--cond-instruments', default=None,
                   help="models trained with instrument conditions: the band to condition on: 'prompt' (the "
                        "prompt's instruments; default, or the --instruments list when given), 'none', or GM programs")
    p.add_argument('--min-new', type=int, default=0, help='no end of piece before this many new notes')
    p.add_argument('--keep-prompt', action='store_true', help='include the prompt notes in the output')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--out', default='generated', help='output path without extension')
    p.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    p.add_argument('--no-cuda-graph', action='store_true', help='decode eagerly on CUDA (same notes, slower)')
    p.add_argument('--max-delta', type=float, default=None, help='cap on the seconds between onsets when writing')
    p.add_argument('--mp3', action='store_true', help='also render MP3 (needs fluidsynth, ffmpeg, a GM soundfont)')
    p.add_argument('--soundfont', default='/usr/share/sounds/sf2/FluidR3_GM.sf2')
    args = p.parse_args()

    device = torch.device('cuda' if args.device in ('auto', 'cuda') and torch.cuda.is_available() else 'cpu')
    dtype = torch.bfloat16 if device.type == 'cuda' and torch.cuda.is_bf16_supported() else torch.float32
    model, path = load_model(args.model, device, dtype)
    multi = bool(model.config.n_programs)
    print(f"{path}: {model.num_params() / 1e6:.0f}M params, {'multi-instrument' if multi else 'piano'}")

    program, allowed = None, None
    if multi and args.instruments == 'piano':
        program = 0
    elif multi and args.instruments != 'sample':
        allowed = parse_programs(args.instruments)
    cond_inst = args.cond_instruments or (','.join(map(str, allowed)) if allowed else 'prompt')
    if cond_inst not in ('prompt', 'none'):
        cond_inst = parse_programs(cond_inst)
    streams, programs, cond = prompt_rows(model, args.prompt, args.prompt_notes, args.num_samples, cond_inst, device)
    torch.manual_seed(args.seed)
    result = generate(model, streams, args.new_notes, programs=programs, cond=cond, temperature=args.temperature,
                      top_k=args.top_k, top_p=args.top_p if args.top_p < 1 else None, min_p=args.min_p,
                      program=program, allowed_programs=allowed, program_temperature=args.instrument_temperature,
                      min_new=args.min_new, cuda_graph=not args.no_cuda_graph)
    n0 = streams[0].size(1)
    start = int(streams[0][0, 0] == BOS_PITCH) if args.keep_prompt else n0
    for r in range(args.num_samples):
        out = Path(f'{args.out}_{r}.mid' if args.num_samples > 1 else f'{args.out}.mid')
        out.parent.mkdir(parents=True, exist_ok=True)
        row_to_midi(result, r, start, args.max_delta).write(str(out))
        new = piece_end(result[0][r], n0) - n0
        print(f'{out}: {new} new notes' + (' (ended with EOS)' if new < args.new_notes else ''))
        mp3 = render_mp3(out, args.soundfont) if args.mp3 else None
        if mp3:
            print(f'  {mp3}')


if __name__ == '__main__':
    main()
