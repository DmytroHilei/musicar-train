"""A checkpoint -> the Hugging Face format of the released models (model.safetensors in bf16 + config.json), and
optionally an upload.

    python export.py runs/my_run --out exports/my_run
    python export.py runs/my_run --out exports/my_run --push user/musicar-mine     # private model repo

The result loads in generate.py and in the research repo's tools (musicar pip package, the Space) like musicar-L.
"""

import argparse
import os

from musicar_train.checkpoint import export_hub


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('checkpoint', help='a run directory (model_bf16.pt = best validation loss) or a checkpoint file')
    p.add_argument('--out', required=True, help='output directory')
    p.add_argument('--push', default='', help='upload to this Hub model repo (created private if new)')
    args = p.parse_args()
    out = export_hub(args.checkpoint, args.out)
    print(f'wrote {out}/model.safetensors and {out}/config.json')
    if args.push:
        os.environ.setdefault('HF_HUB_DISABLE_XET', '1')  # Xet uploads of big files failed more than once
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(args.push, private=True, exist_ok=True)
        api.upload_folder(repo_id=args.push, folder_path=str(out), commit_message='musicar-train export')
        print(f'uploaded to https://huggingface.co/{args.push} (private unless it existed)')


if __name__ == '__main__':
    main()
