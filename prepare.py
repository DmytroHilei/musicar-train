"""MIDI files -> token stores for train.py.

    python prepare.py data/raw/maestro --out data/stores/maestro
    python prepare.py a.tar.gz b.zip list.txt --out data/stores/mix --dedup prefix --workers 32
    python prepare.py --summary data/stores/maestro_train

Sources: directories (searched recursively), .tar / .tar.gz / .tgz / .zip archives (read without unpacking), .txt
lists of paths, single MIDI files. Writes <out>_train and <out>_validation (about 1% of the files, chosen by content
hash, so a rebuild with more files keeps the same split) and <out>_train/prepare_report.json.
"""

import argparse
import json

from musicar_train.store import build_store, store_summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('sources', nargs='*', help='MIDI directories, archives, .txt lists or files')
    p.add_argument('--out', help='output prefix: <out>_train and <out>_validation')
    p.add_argument('--piano', action='store_true',
                   help='one piano stream (drums dropped, every other track merged) for piano-only models; '
                        'default: multi-instrument (GM program per note, drums = 128)')
    p.add_argument('--pedal', action='store_true',
                   help='extend notes held by the sustain pedal (CC64) to the pedal release (off by default; the '
                        'released models were trained without it)')
    p.add_argument('--absolute-time', action='store_true',
                   help="delta_time from quantized onsets, so grid-aligned MIDI doesn't drift (off by default: the "
                        "released models round every gap separately; see musicar_train/tokenizer.py)")
    p.add_argument('--dedup', choices=['none', 'exact', 'prefix'], default='exact',
                   help="exact = drop files with the same notes as an earlier one; prefix = also the same first "
                        "--prefix-notes pitches (catches re-exports with other tempos / instruments)")
    p.add_argument('--prefix-notes', type=int, default=128)
    p.add_argument('--min-notes', type=int, default=64, help='drop files with fewer notes')
    p.add_argument('--val-permille', type=int, default=10, help='validation share in 1/1000 (default 10 = 1%%)')
    p.add_argument('--workers', type=int, default=None, help='tokenizer processes (default: CPU cores, at most 32)')
    p.add_argument('--limit', type=int, default=0, help='only the first N MIDI files (quick trials)')
    p.add_argument('--summary', nargs='+', metavar='STORE', help='print what these stores hold and exit')
    args = p.parse_args()
    if args.summary:
        for s in args.summary:
            print(store_summary(s))
        return
    if not args.sources or not args.out:
        p.error('give MIDI sources and --out')
    report = build_store(args.sources, args.out, multi=not args.piano, pedal=args.pedal,
                         absolute_time=args.absolute_time, dedup=args.dedup,
                         prefix_notes=args.prefix_notes, min_notes=args.min_notes, val_permille=args.val_permille,
                         workers=args.workers, limit=args.limit)
    print(json.dumps(report, indent=1))
    for split in ('train', 'validation'):
        print(store_summary(f'{args.out}_{split}'))


if __name__ == '__main__':
    main()
