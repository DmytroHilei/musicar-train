"""Checkpoints: finding, reading, growing and saving them.

Files in a run directory:
    ckpt.pt         full resumable state (fp32 weights, optimizer, step, settings); the run resumes from it
    model_bf16.pt   bf16 weights of the best validation loss so far (for generation and fine-tunes)
    progress.json   the latest step / speed / losses (cloud/status.sh)

The format is the research repo's: its generate.py, the musicar pip package and the Hugging Face Space read these
files, and the released models load here. A Hub export (export.py) is model.safetensors + config.json.
"""

import json
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from musicar_train.model import GPT, ModelConfig

OWNER = 'Dimitri-206265'
RELEASED = ('musicar-L', 'musicar-S', 'musicar-S-piano')
# every model_args key of the research repo, with the value meaning 'off', so its tools load our checkpoints
RESEARCH_ARGS = dict(n_kv_head=0, n_styles=0, n_remain=0, n_progress=0, text_dim=0, text_center=False, text_prefix=0,
                     section_len=0, section_lead=0, section_slots=4, section_mode='prefix', section_xattn_every=2,
                     section_repeat=0, linear_attn='', heads='cascade', text_sink=False, text_prefix_after=False)
# what checkpoints older than a key used
LEGACY = dict(n_programs=0, pos_emb='learned', rope_base=10000.0, norm='layernorm', mlp='gelu', qk_norm=False,
              cond_inst=False, n_density=0)
ARCH_KEYS = ('block_size', 'pitch_size', 'velocity_size', 'duration_size', 'delta_time_size', 'n_layer', 'n_head',
             'n_embd', 'bias', 'cond_inst', 'n_density', 'n_programs', 'pos_emb', 'rope_base', 'norm', 'mlp', 'qk_norm')


def resolve(name):
    """A checkpoint file: a local file, the best file of a run directory (model_bf16.pt, ckpt.pt, model.safetensors),
    or a Hub model ('musicar-L' / 'musicar-S' / 'musicar-S-piano', 'user/repo', 'hf:user/repo'): its
    model.safetensors with config.json, downloaded once into the Hugging Face cache."""
    name = str(name)
    path = Path(name).expanduser()
    if path.is_dir():
        for f in ('model_bf16.pt', 'ckpt.pt', 'model.safetensors'):
            if (path / f).exists():
                return path / f
        raise FileNotFoundError(f"{path}: no model_bf16.pt, ckpt.pt or model.safetensors")
    if path.exists():
        return path
    repo = name[3:] if name.startswith('hf:') else f'{OWNER}/{name}' if name in RELEASED else name
    if repo.count('/') != 1 or name.endswith(('.pt', '.safetensors')):
        raise FileNotFoundError(f"{name}: no such checkpoint file or directory, nor a Hub model "
                                f"({', '.join(RELEASED)} or user/repo)")
    from huggingface_hub import hf_hub_download
    hf_hub_download(repo, 'config.json')
    return Path(hf_hub_download(repo, 'model.safetensors'))


def read(path):
    """{'model': state dict, 'model_args': ..., 'iter_num': ...} from a .pt or a .safetensors (+ config.json) file."""
    path = Path(path)
    if path.suffix == '.safetensors':
        from safetensors.torch import load_file
        meta = json.loads((path.parent / 'config.json').read_text())
        return dict(meta, model=load_file(str(path)))
    try:
        import torchao.optim  # noqa: F401  (registers 8-bit AdamW state classes for weights_only loading)
    except ImportError:
        pass
    return torch.load(path, map_location='cpu', weights_only=True, mmap=True)  # mmap: GPUs of one machine share pages


def check_supported(args, where):
    """Refuse checkpoints with parts this code doesn't have (text input, sections, GQA, ...)."""
    unsupported = [k for k, off in RESEARCH_ARGS.items() if k in args and args[k] not in (off, None)
                   and not (k == 'n_kv_head' and args[k] == args.get('n_head'))]
    if unsupported:
        raise SystemExit(f"{where}: this checkpoint uses {', '.join(unsupported)}, like musicar-L-caption's text "
                         f"input; musicar-train handles the base models only. Use the research repo for it.")


def model_config(args, **overrides):
    """ModelConfig from a checkpoint's model_args (keys it predates take their legacy value)."""
    fields = ModelConfig.__dataclass_fields__
    values = {k: args.get(k, LEGACY.get(k, fields[k].default)) for k in fields if k in args or k in LEGACY}
    values.update(overrides)
    return ModelConfig(**values)


def model_args(config):
    """A ModelConfig as the model_args a checkpoint stores (with the research repo's extra keys, all off)."""
    return {**{k: getattr(config, k) for k in ARCH_KEYS}, **RESEARCH_ARGS}


def strip_compile_prefix(state_dict):
    return {k[len('_orig_mod.'):] if k.startswith('_orig_mod.') else k: v for k, v in state_dict.items()}


def finetune_config(saved, cfg):
    """The model of a fine-tune: the checkpoint's architecture, grown where the data needs it: pitch vocabulary to 130
    (BOS / EOS), instruments (a piano model fine-tuned on multi-instrument data), RoPE context = block_size (learned
    positions: stretched if longer)."""
    over = dict(pitch_size=max(saved.get('pitch_size', 128), 130), dropout=cfg.dropout,
                label_smoothing=cfg.label_smoothing)
    if cfg.instruments == 'multi' and not saved.get('n_programs'):
        over['n_programs'] = 129
    pos = saved.get('pos_emb', LEGACY['pos_emb'])
    over['block_size'] = cfg.block_size if pos == 'rope' else max(saved['block_size'], cfg.block_size)
    return model_config(saved, **over)


def load_grown(model, state_dict):
    """Load weights into a model that may be larger: extra rows (pitch 128 -> 130) keep their fresh init, missing
    tables (instruments) start at zero so the model begins exactly where the checkpoint was, a learned position table
    is stretched to a longer context. Returns the names that changed."""
    own = model.state_dict()
    changed = [k for k in own if k not in state_dict]
    for k in changed:
        if k.startswith('cascade.cond_emb.program.') or k == 'cascade.heads.program.out.weight':
            state_dict[k] = torch.zeros_like(own[k])  # new instrument head: a uniform guess at first
    for k, v in list(state_dict.items()):
        if k not in own:
            raise KeyError(f"checkpoint parameter {k} has no place in this model")
        if k == 'transformer.wpe.weight' and own[k].shape[0] > v.shape[0]:
            state_dict[k] = F.interpolate(v.float().t()[None], size=own[k].shape[0], mode='linear',
                                          align_corners=True)[0].t().to(v.dtype)
            changed.append(f'{k} (stretched {v.shape[0]} -> {own[k].shape[0]})')
        elif own[k].shape != v.shape:
            assert own[k].shape[1:] == v.shape[1:] and own[k].shape[0] >= v.shape[0], \
                f"{k}: can't grow {tuple(v.shape)} -> {tuple(own[k].shape)}"
            grown = own[k].clone()
            grown[:v.shape[0]] = v
            state_dict[k] = grown
            changed.append(k)
    model.load_state_dict(state_dict, strict=False)
    return changed


def load_model(name, device='cpu', dtype=torch.float32):
    """A model for generation (eval mode, dropout 0) from any checkpoint resolve() finds. Returns (model, path)."""
    path = resolve(name)
    ck = read(path)
    check_supported(ck['model_args'], path)
    model = GPT(model_config(ck['model_args'], dropout=0.0))
    model.load_state_dict(strip_compile_prefix(ck['model']))
    return model.eval().to(device=device, dtype=dtype), path


def bf16_state(model):
    return {k: v.to('cpu', torch.bfloat16) if v.is_floating_point() else v.cpu() for k, v in model.state_dict().items()}


def save_atomic(obj, path):
    """torch.save to path.tmp, then rename: a crash mid-save keeps the old file."""
    path = str(path)
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    torch.save(obj, path + '.tmp')
    os.replace(path + '.tmp', path)


def export_hub(src, out_dir):
    """A checkpoint -> out_dir/model.safetensors (bf16) + config.json, the format of the released models."""
    from safetensors.torch import save_file
    ck = read(resolve(src))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    state = {k: v.to(torch.bfloat16).contiguous() if v.is_floating_point() else v.contiguous()
             for k, v in strip_compile_prefix(ck['model']).items()}
    save_file(state, str(out / 'model.safetensors'))
    meta = dict(library='musicar (musicar-train)', model_args={**ck['model_args'], 'dropout': 0.0}, dtype='bfloat16',
                iter_num=ck.get('iter_num'))
    (out / 'config.json').write_text(json.dumps(meta, indent=1))
    return out
