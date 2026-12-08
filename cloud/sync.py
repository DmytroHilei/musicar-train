"""Move token stores and checkpoints through private Hugging Face repos (needs HF_TOKEN, in cloud/secrets.env
or the environment).

  data-up     python cloud/sync.py data-up --repo user/musicar-data data/stores/mydata_train data/stores/mydata_validation
  data-down   python cloud/sync.py data-down --repo user/musicar-data [--stores mydata_train,mydata_validation]
  ckpt-push   python cloud/sync.py ckpt-push --out-dir runs/xl_1b --repo user/xl_1b-ckpt
  ckpt-loop   the same every --every-min minutes while the run is going (cloud/launch.sh starts it)
  ckpt-pull   python cloud/sync.py ckpt-pull --out-dir runs/xl_1b --repo user/xl_1b-ckpt   (then launch again)

Data: one folder per store in a private dataset repo, plus manifest.json (size and sha256 of every file); data-down
checks every file against it. Checkpoints: ckpt.pt, model_bf16.pt, settings.json and progress.json in one commit to a
private model repo; older commits are squashed away, so the repo holds one checkpoint.
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CKPT_FILES = ('ckpt.pt', 'model_bf16.pt', 'settings.json', 'progress.json')


def load_secrets():
    path = ROOT / 'cloud' / 'secrets.env'
    if path.exists():
        for line in path.read_text().splitlines():
            key, sep, value = line.partition('=')
            value = value.split('#')[0].strip()
            if sep and key.strip() and not key.startswith('#') and value:
                os.environ.setdefault(key.strip(), value)
    os.environ.setdefault('HF_HUB_DISABLE_XET', '1')  # Xet uploads of multi-GB files failed more than once


def log(msg):
    print(f'[sync {time.strftime("%F %T")}] {msg}', flush=True)


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def data_up(args):
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(args.repo, repo_type='dataset', private=True, exist_ok=True)
    manifest = {}
    try:
        from huggingface_hub import hf_hub_download
        manifest = json.loads(Path(hf_hub_download(args.repo, 'manifest.json', repo_type='dataset')).read_text())
    except Exception:  # noqa: BLE001  (a new repo)
        pass
    for store in map(Path, args.stores):
        if not (store / 'meta.json').exists():
            raise SystemExit(f'{store}: not a complete token store (no meta.json)')
        log(f'{store.name}: hashing')
        for f in sorted(store.iterdir()):
            if f.is_file():
                manifest[f'{store.name}/{f.name}'] = dict(size=f.stat().st_size, sha256=sha256(f))
        log(f'{store.name}: uploading {sum(f.stat().st_size for f in store.iterdir()) / 1e9:.2f} GB')
        api.upload_folder(repo_id=args.repo, repo_type='dataset', folder_path=str(store), path_in_repo=store.name,
                          commit_message=store.name)
    api.upload_file(path_or_fileobj=json.dumps(manifest, indent=1).encode(), path_in_repo='manifest.json',
                    repo_id=args.repo, repo_type='dataset', commit_message='manifest')
    log(f'done: {len(manifest)} files in {args.repo}')


def data_down(args):
    from huggingface_hub import snapshot_download
    out = Path(args.out)
    patterns = ['manifest.json'] + ([f'{s}/*' for s in args.stores.split(',')] if args.stores else ['*'])
    log(f'downloading {args.repo} -> {out}')
    snapshot_download(args.repo, repo_type='dataset', local_dir=str(out), allow_patterns=patterns,
                      max_workers=args.workers)
    manifest = json.loads((out / 'manifest.json').read_text())
    if args.stores:
        manifest = {k: v for k, v in manifest.items() if k.split('/')[0] in args.stores.split(',')}
    bad = []
    for rel, entry in manifest.items():
        f = out / rel
        if not f.exists() or f.stat().st_size != entry['size'] or sha256(f) != entry['sha256']:
            bad.append(rel)
    if bad:
        raise SystemExit(f'{len(bad)} files missing or corrupt, first ones {bad[:3]}: run data-down again')
    log(f'verified {len(manifest)} files (sha256)')


def ckpt_push(args, last=None):
    """Push the run's files if ckpt.pt changed since `last` (its mtime); returns the pushed mtime."""
    from huggingface_hub import HfApi
    out = Path(args.out_dir)
    ckpt = out / 'ckpt.pt'
    if not ckpt.exists():
        log(f'nothing to push yet: no {ckpt}')
        return last
    mtime = ckpt.stat().st_mtime
    if last is not None and mtime == last:
        return last
    snap = out / '.push'  # hard links: a save during the upload can't mix two versions
    shutil.rmtree(snap, ignore_errors=True)
    snap.mkdir()
    for name in CKPT_FILES:
        if (out / name).exists():
            os.link(out / name, snap / name)
    api = HfApi()
    api.create_repo(args.repo, private=True, exist_ok=True)
    progress = json.loads((snap / 'progress.json').read_text()) if (snap / 'progress.json').exists() else {}
    for attempt in range(1, 4):
        try:
            api.upload_folder(repo_id=args.repo, folder_path=str(snap),
                              commit_message=f"step {progress.get('iter', '?')}")
            break
        except Exception as e:  # noqa: BLE001  (network trouble: retry)
            log(f'push failed ({type(e).__name__}: {str(e)[:200]}), attempt {attempt}/3')
            if attempt == 3:
                shutil.rmtree(snap, ignore_errors=True)
                return last
            time.sleep(60)
    try:
        api.super_squash_history(repo_id=args.repo)  # drop the older checkpoints' commits (storage stays one copy)
    except Exception as e:  # noqa: BLE001
        log(f'note: could not squash the history: {e}')
    shutil.rmtree(snap, ignore_errors=True)
    log(f"pushed {out} (step {progress.get('iter', '?')}) to {args.repo}")
    return mtime


def ckpt_loop(args):
    last = None
    while True:
        last = ckpt_push(args, last)
        if (Path(args.out_dir) / 'DONE').exists() or (Path(args.out_dir) / 'STOP').exists():
            ckpt_push(args, last)
            log('run finished or stopped: last push done')
            return
        time.sleep(60 * args.every_min)


def ckpt_pull(args):
    from huggingface_hub import hf_hub_download, list_repo_files
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = [f for f in list_repo_files(args.repo) if f in CKPT_FILES]
    for f in files:
        path = hf_hub_download(args.repo, f, local_dir=str(out))
        log(f'{path}')
    log(f'{len(files)} files from {args.repo} in {out}; the same launch command resumes from ckpt.pt')


def main():
    load_secrets()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('data-up')
    a.add_argument('--repo', required=True)
    a.add_argument('stores', nargs='+')
    a = sub.add_parser('data-down')
    a.add_argument('--repo', required=True)
    a.add_argument('--stores', default='', help='comma-separated store names (default: all)')
    a.add_argument('--out', default=str(ROOT / 'data' / 'stores'))
    a.add_argument('--workers', type=int, default=8)
    for name in ('ckpt-push', 'ckpt-loop', 'ckpt-pull'):
        a = sub.add_parser(name)
        a.add_argument('--out-dir', required=True)
        a.add_argument('--repo', required=True)
        a.add_argument('--every-min', type=float, default=60)
    args = p.parse_args()
    dict(**{'data-up': data_up, 'data-down': data_down, 'ckpt-push': ckpt_push, 'ckpt-loop': ckpt_loop,
            'ckpt-pull': ckpt_pull})[args.cmd](args)


if __name__ == '__main__':
    sys.exit(main())
