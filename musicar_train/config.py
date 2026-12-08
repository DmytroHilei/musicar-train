"""Run settings. Every default lives in Config below; a TOML file overrides what differs, and key=value on the command
line overrides that:

    python train.py configs/small.toml
    python train.py configs/small.toml max_iters=200 wandb=true train_data='["data/stores/maestro_train"]'

Values on the command line are read as TOML (numbers, true / false, ["lists"]); anything else is a string. A TOML file
may group keys under [section] headers: only the key names matter. An unknown key is an error.
"""

import dataclasses
import difflib
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

# model sizes: name -> (n_layer, n_embd, n_head), head size 64
SIZES = {
    'tiny': (4, 256, 4),          # ~5M: smoke tests
    'small': (14, 768, 12),       # ~108M: the proof-run size (the scaling study's 14x768)
    'medium': (20, 1024, 16),     # ~270M
    'musicar_l': (28, 1152, 18),  # 464M: musicar-L
    'xl': (28, 1664, 26),         # ~0.97B
    'xxl': (37, 2112, 33),        # ~2.03B
}


@dataclass
class Config:
    # ---------------------------------------------------------------------------------------------------- run
    run_name: str = 'run'
    out_dir: str = ''                     # '' = runs/<run_name>. A run whose out_dir has ckpt.pt resumes from it
    init_from: str = 'scratch'            # 'scratch' | 'finetune' (the weights of init_ckpt, fresh optimizer)
    init_ckpt: str = ''                   # finetune: a checkpoint file or run dir, a released model ('musicar-L',
                                          # 'musicar-S', 'musicar-S-piano') or a Hub id 'user/repo'
    # ---------------------------------------------------------------------------------------------------- data
    train_data: list = field(default_factory=lambda: ['data/stores/maestro_train'])  # token store dirs
    train_weights: list = field(default_factory=list)  # one sampling weight per train store; [] = by size
    val_data: list = field(default_factory=list)  # [] = '<name>_validation' next to every '<name>_train' store
    instruments: str = 'multi'            # 'multi' = GM programs + drums; 'piano' = one piano stream
    # ---------------------------------------------------------------------------------------------------- model
    size: str = 'small'                   # a name in SIZES, or '' to use n_layer / n_embd / n_head
    n_layer: int = 0
    n_embd: int = 0
    n_head: int = 0
    block_size: int = 2048                # context in notes
    # ---------------------------------------------------------------------------------------------------- length
    # the first of these that is set decides the number of optimizer steps
    max_iters: int = 0
    train_notes: float = 0.0              # notes to train on, like 2e9
    epochs: float = 1.0                   # passes over the train data (by the sampling weights)
    batch_notes: int = 65536              # notes per optimizer step over all GPUs (block_size x windows)
    # ---------------------------------------------------------------------------------------------------- optimizer
    optimizer: str = 'normuon'            # 'normuon' | 'muon' (block matrices; AdamW for the rest) | 'adamw' | 'adamw8bit'
    learning_rate: float = 1e-3
    min_lr: float = 0.0
    weight_decay: float = 0.1
    warmup_iters: int = -1                # -1 = min(1000, 5% of the run)
    cooldown_frac: float = 0.2            # WSD: constant LR, then a 1 - sqrt decay to min_lr over this last share
    # ---------------------------------------------------------------------------------------------------- augmentation
    aug_transpose: list = field(default_factory=lambda: [-5, 5])  # semitones per window (drums never move)
    aug_tempo: float = 0.0                # time stretch up to x(1 + aug_tempo) either way per window; 0 = off
    # ---------------------------------------------------------------------------------------------------- output
    eval_every: int = 0                   # steps between evaluations; 0 = 50 per run
    eval_windows: int = 200               # fixed validation windows (evenly spread over the val stores)
    ckpt_every_min: float = 30.0          # resumable out_dir/ckpt.pt every N minutes, at the end and on SIGTERM
    wandb: bool = False
    wandb_project: str = 'musicar-train'
    sample_at_end: bool = True            # rank 0 continues a validation window at the end: out_dir/sample.mid
    # ---------------------------------------------------------------------------------------------------- machine
    device: str = 'auto'                  # 'auto' = CUDA when available
    micro_batch: int = 0                  # windows per GPU per forward pass; 0 = the largest that fits (probed)
    act_ckpt: int = 0                     # activation checkpointing of the first N blocks (-1 = all; probe may set it)
    compile: bool = True
    fp8: str = 'auto'                     # 'auto' = on for sm_89+ GPUs when torchao is installed | 'on' | 'off'
    num_workers: int = 4
    seed: int = 1337
    bench_steps: int = 0                  # > 0: time this many steps, print one BENCH line, exit (cloud/preflight.py)
    max_minutes: float = 0.0              # > 0: save ckpt.pt and exit 0 after this many minutes (the same command resumes)

    # ======================================================================================== advanced
    # The musicar-L recipe and the scaling study's settings. They need no change for a normal run.
    pos_emb: str = 'rope'                 # 'rope' | 'learned' (only for old checkpoints)
    rope_base: float = 10000.0
    norm: str = 'rmsnorm'                 # 'rmsnorm' | 'layernorm'
    mlp: str = 'swiglu'                   # 'swiglu' | 'gelu'
    qk_norm: bool = True
    cond_inst: bool = True                # condition on the window's instrument set (multi only)
    n_density: int = 16                   # condition on the window's notes/s level (0 = off)
    cond_dropout: float = 0.15            # share of windows trained with the conditions 'none'
    dropout: float = 0.0
    label_smoothing: float = 0.0
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    lr_schedule: str = 'wsd'              # 'wsd' | 'cosine'
    muon_momentum: float = 0.95
    muon_bf16: bool = True                # Muon momentum in bf16 (half the optimizer state)
    fp8_cache_weights: bool = True        # cast each weight to fp8 once per step, not in every micro-batch
    min_notes: int = 64                   # shorter files are left out
    phase0: float = 0.05                  # epoch plan: share of files tiled from their first note in each epoch
    val_short_files: bool = False         # False = only files longer than the context (as musicar-L's val CE)
    oom_fallback: bool = True             # single GPU: a CUDA OOM halves the micro-batch and redoes the step

    # ------------------------------------------------------------------------------------------- derived
    def finish(self):
        """Derived values and checks, after all overrides."""
        if self.size:
            if self.size not in SIZES:
                raise ValueError(f"size={self.size!r}: one of {', '.join(SIZES)}, or '' with n_layer / n_embd / n_head")
            self.n_layer, self.n_embd, self.n_head = SIZES[self.size]
        if not self.out_dir:
            self.out_dir = str(Path('runs') / self.run_name)
        if isinstance(self.train_data, str):
            self.train_data = [self.train_data]
        if isinstance(self.val_data, str):
            self.val_data = [self.val_data]
        if not self.val_data:
            self.val_data = [s[:-len('_train')] + '_validation' for s in self.train_data if s.endswith('_train')]
        checks = [
            (self.init_from in ('scratch', 'finetune'), "init_from: 'scratch' or 'finetune'"),
            (self.init_from != 'finetune' or self.init_ckpt, 'init_from=finetune needs init_ckpt'),
            (self.instruments in ('multi', 'piano'), "instruments: 'multi' or 'piano'"),
            (self.optimizer in ('normuon', 'muon', 'adamw', 'adamw8bit'), f'optimizer={self.optimizer!r}'),
            (self.fp8 in ('auto', 'on', 'off'), "fp8: 'auto', 'on' or 'off'"),
            (self.lr_schedule in ('wsd', 'cosine'), "lr_schedule: 'wsd' or 'cosine'"),
            (not self.train_weights or len(self.train_weights) == len(self.train_data),
             f'{len(self.train_weights)} train_weights for {len(self.train_data)} train stores'),
            (len(self.aug_transpose) == 2 and self.aug_transpose[0] <= 0 <= self.aug_transpose[1],
             'aug_transpose: [lowest <= 0, highest >= 0]'),
            (self.n_layer > 0 and self.n_embd > 0 and self.n_head > 0, 'set size or n_layer / n_embd / n_head'),
            (self.n_embd % 4 == 0 and self.n_embd % self.n_head == 0, 'n_embd: a multiple of 4 and of n_head'),
            (self.val_data, 'no val_data: set it (train stores not named <name>_train have no default)'),
        ]
        for ok, msg in checks:
            if not ok:
                raise ValueError(msg)
        return self

    def to_dict(self):
        return dataclasses.asdict(self)


def parse_value(text):
    """A command-line value as TOML ('1e-3', 'true', '[1, 2]', '"x"'), else the plain string."""
    try:
        return tomllib.loads(f'v = {text}')['v']
    except tomllib.TOMLDecodeError:
        return text


def _flatten(d):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            for k2, v2 in _flatten(v).items():
                if k2 in out:
                    raise ValueError(f"key {k2!r} appears twice")
                out[k2] = v2
        else:
            out[k] = v
    return out


def apply(cfg, values, source):
    fields = {f.name: f for f in dataclasses.fields(Config)}
    for key, value in values.items():
        key = key.replace('-', '_')
        if key not in fields:
            close = difflib.get_close_matches(key, fields, n=1)
            raise ValueError(f"{source}: unknown setting {key!r}" + (f" (did you mean {close[0]!r}?)" if close else ''))
        default = getattr(Config(), key)
        if isinstance(default, bool):
            if not isinstance(value, bool):
                raise ValueError(f"{source}: {key} needs true or false, got {value!r}")
        elif isinstance(default, int):
            if isinstance(value, float) and value.is_integer():
                value = int(value)
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"{source}: {key} needs an integer, got {value!r}")
        elif isinstance(default, float):
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError(f"{source}: {key} needs a number, got {value!r}")
            value = float(value)
        elif isinstance(default, list):
            value = value if isinstance(value, list) else [value]
        elif isinstance(default, str):
            value = str(value)
        setattr(cfg, key, value)


def load_config(argv):
    """Config from TOML files and key=value arguments, in order."""
    cfg = Config()
    for arg in argv:
        if '=' in arg and not arg.endswith('.toml'):
            key, _, value = arg.partition('=')
            apply(cfg, {key.lstrip('-'): parse_value(value)}, 'command line')
        else:
            with open(arg, 'rb') as f:
                apply(cfg, _flatten(tomllib.load(f)), arg)
    return cfg.finish()


def from_dict(d):
    """A Config from a checkpoint's saved settings (keys this version doesn't know are ignored)."""
    names = {f.name for f in dataclasses.fields(Config)}
    cfg = Config()
    for k, v in d.items():
        if k in names:
            setattr(cfg, k, v)
    return cfg
