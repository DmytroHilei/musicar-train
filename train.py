"""Train or fine-tune a musicar model.

    python train.py configs/smoke.toml                                  # one GPU, or the CPU
    python train.py configs/small.toml max_iters=500 run_name=try1     # any setting on the command line
    torchrun --standalone --nproc_per_node=8 train.py configs/xl_1b.toml   # 8 GPUs of one machine

Every setting and its default: musicar_train/config.py. A run writes to out_dir (default runs/<run_name>):
    ckpt.pt          resumable state: every ckpt_every_min minutes, at the end, on SIGTERM / Ctrl-C, at max_minutes
    model_bf16.pt    bf16 weights at the best validation loss (generate.py, fine-tunes, export.py)
    settings.json    the resolved settings of the run (sizes, batch split, number of steps)
    progress.json    latest step, losses, speed, ETA (cloud/status.sh reads it)
    sample.mid       a continuation of a validation piece by the final model (sample_at_end)
Running the same command again resumes from ckpt.pt (same data order, same LR schedule).
"""

import json
import math
import os
import signal
import sys
import time
from contextlib import nullcontext
from pathlib import Path

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')  # before CUDA starts: less fragmentation

import logging

logging.getLogger('torch.utils._pytree').setLevel(logging.ERROR)  # a torchao import-time deprecation notice

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from musicar_train import checkpoint as ckpt_io
from musicar_train.config import load_config
from musicar_train.data import StepSampler, TrainWindows, ValWindows, store_sizes, window_conditions
from musicar_train.fp8 import convert_fp8, fp8_supported, refresh_fp8_weights
from musicar_train.model import GPT, ModelConfig, STREAM_ORDER
from musicar_train.optim import build_optimizer, lr_at, set_lr

# settings that decide which windows a step sees: changing them on a resume changes the data order
DATA_KEYS = ('train_data', 'train_weights', 'seed', 'block_size', 'batch_notes', 'min_notes', 'phase0',
             'aug_transpose', 'aug_tempo', 'cond_dropout')


def duration(seconds):
    return f'{seconds / 3600:.1f} h' if seconds >= 3600 else f'{seconds / 60:.0f} min' if seconds >= 60 \
        else f'{seconds:.0f} s'


class Run:
    """The state of one training process (one per GPU under torchrun)."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.world = int(os.environ.get('WORLD_SIZE', '1'))
        self.rank = int(os.environ.get('RANK', '0'))
        local = int(os.environ.get('LOCAL_RANK', '0'))
        if cfg.device == 'cuda' and not torch.cuda.is_available():
            raise SystemExit('device=cuda, but no CUDA GPU is visible')
        if cfg.device in ('auto', 'cuda') and torch.cuda.is_available():
            self.device = torch.device('cuda', local)
            torch.cuda.set_device(self.device)
        else:
            self.device = torch.device('cpu')
        if self.world > 1:
            if self.device.type == 'cuda':
                dist.init_process_group('nccl', device_id=self.device)
            else:
                dist.init_process_group('gloo')
        self.master = self.rank == 0
        self.cuda = self.device.type == 'cuda'
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        self.bf16 = self.cuda and torch.cuda.is_bf16_supported()
        self.ctx = torch.autocast('cuda', dtype=torch.bfloat16) if self.bf16 else nullcontext()
        self.out = Path(cfg.out_dir)
        self.stop = []

    def log(self, *args):
        if self.master:
            print(*args, flush=True)

    def all_max(self, values):
        """Element-wise max of a list of numbers over the ranks (the same decision on every GPU)."""
        if self.world == 1:
            return values
        t = torch.tensor(values, dtype=torch.float64, device=self.device)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return t.tolist()

    # ------------------------------------------------------------------------------------------------ model
    def build_model(self, resume):
        cfg = self.cfg
        multi = cfg.instruments == 'multi'
        torch.manual_seed(cfg.seed)  # the same fresh weights on every rank
        if resume is not None:
            args = resume['model_args']
            over = dict(dropout=cfg.dropout, label_smoothing=cfg.label_smoothing)
            if args.get('pos_emb') == 'rope':
                over['block_size'] = cfg.block_size
            elif cfg.block_size > args['block_size']:
                raise SystemExit(f"block_size={cfg.block_size}: this run's learned positions stop at "
                                 f"{args['block_size']}")
            model = GPT(ckpt_io.model_config(args, **over))
            model.load_state_dict(ckpt_io.strip_compile_prefix(resume['model']))
            return model, 'resumed'
        if cfg.init_from == 'finetune':
            path = ckpt_io.resolve(cfg.init_ckpt)
            ck = ckpt_io.read(path)
            ckpt_io.check_supported(ck['model_args'], path)
            model = GPT(ckpt_io.finetune_config(ck['model_args'], cfg))
            changed = ckpt_io.load_grown(model, ckpt_io.strip_compile_prefix(ck['model']))
            note = f"fine-tune of {path}" + (f" (iter {ck['iter_num']})" if ck.get('iter_num') is not None else '')
            if changed:
                note += '; new or grown: ' + ', '.join(changed[:8]) + (' ...' if len(changed) > 8 else '')
            return model, note
        mc = ModelConfig(block_size=cfg.block_size, n_layer=cfg.n_layer, n_head=cfg.n_head, n_embd=cfg.n_embd,
                         dropout=cfg.dropout, label_smoothing=cfg.label_smoothing, cond_inst=cfg.cond_inst and multi,
                         n_density=cfg.n_density, n_programs=129 if multi else 0, pos_emb=cfg.pos_emb,
                         rope_base=cfg.rope_base, norm=cfg.norm, mlp=cfg.mlp, qk_norm=cfg.qk_norm)
        return GPT(mc), 'from scratch'

    def use_fp8(self):
        cfg, mc = self.cfg, self.raw.config
        shapes_ok = cfg.block_size % 16 == 0 and mc.n_embd % 16 == 0
        if cfg.fp8 == 'off':
            return False
        ok = self.cuda and fp8_supported('cuda') and shapes_ok
        try:
            import torchao.float8  # noqa: F401
        except ImportError:
            ok = False
        if cfg.fp8 == 'on' and not ok:
            raise SystemExit('fp8=on needs an sm_89+ GPU (RTX 40xx / 50xx, L40S, H100, B200), torchao, and '
                             'block_size and n_embd divisible by 16; use fp8=auto or off')
        return ok and (cfg.compile or cfg.fp8 == 'on')  # without compile fp8 is about 2x slower than bf16

    # ------------------------------------------------------------------------------------------------ batches
    def to_inputs(self, batch):
        """A loader batch -> (streams, program, cond, targets) on the device."""
        x, y, keep = (t.to(self.device, non_blocking=True) for t in batch)
        mc = self.raw.config
        streams = [x[..., j] for j in range(4)]
        program = x[..., 4] if mc.n_programs else None
        cond = None
        if mc.cond_inst or mc.n_density:
            cond = window_conditions(streams[0], streams[3], program, mc.n_programs, mc.n_density, keep)
        return streams, program, cond, list(y.unbind(-1))

    def loader(self, start_iter, micro):
        sampler = StepSampler(start_iter * self.per_step, self.max_iters * self.per_step, micro, self.world,
                              self.rank)
        workers = self.cfg.num_workers
        return iter(DataLoader(self.train_set, batch_size=micro, sampler=sampler, num_workers=workers,
                               pin_memory=self.cuda, prefetch_factor=4 if workers else None, drop_last=True))

    # ------------------------------------------------------------------------------------------------ memory
    def probe_micro(self):
        """The largest micro-batch (a divisor of the windows per GPU per step) whose eager forward + backward fits in
        85% of the GPU (75% with several GPUs) next to the optimizer state; activation checkpointing of all blocks if
        even 1 window doesn't fit without it. Compiled steps can need a little more (one GPU: the OOM fallback
        steps down)."""
        cfg, raw, T = self.cfg, self.raw, self.cfg.block_size
        total = torch.cuda.get_device_properties(self.device).total_memory
        n_muon = sum(p.numel() for p in raw.transformer.h.parameters() if p.dim() == 2) \
            if cfg.optimizer in ('normuon', 'muon') else 0
        n_other = raw.num_params() - n_muon
        state = n_muon * (2 if cfg.muon_bf16 else 4) + n_other * (2 if cfg.optimizer == 'adamw8bit' else 8)
        if n_muon:  # Newton-Schulz temporaries of the largest batch of same-shaped matrices
            state += 8 * max(p.numel() for p in raw.transformer.h.parameters() if p.dim() == 2) * 12
        budget = (0.85 if self.world == 1 else 0.75) * total  # one GPU has the OOM fallback; DDP ranks can't
        sizes = [raw.config.pitch_size, raw.config.velocity_size, raw.config.duration_size,
                 raw.config.delta_time_size] + ([raw.config.n_programs] if raw.config.n_programs else [])
        candidates = [m for m in range(min(self.per_rank, 64), 0, -1) if self.per_rank % m == 0]
        for act in ([cfg.act_ckpt] if cfg.act_ckpt else [0, -1]):
            raw.act_ckpt = act
            for m in candidates:
                fits = False
                try:
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(self.device)
                    x = torch.stack([torch.randint(0, n, (m, T + 1)) for n in sizes], -1)
                    batch = (x[:, :-1], x[:, 1:], torch.ones(m, dtype=torch.bool))
                    streams, program, cond, targets = self.to_inputs(batch)
                    with self.ctx:
                        _, loss = raw(*streams, program=program, cond=cond, targets=targets)
                    loss.backward()
                    fits = torch.cuda.max_memory_allocated(self.device) + state < budget
                except torch.OutOfMemoryError:
                    pass
                raw.zero_grad(set_to_none=True)
                streams = program = cond = targets = loss = batch = x = None
                torch.cuda.empty_cache()
                if fits:
                    return m, act
        raise SystemExit(f'not even 1 window of {T} notes fits on this GPU with activation checkpointing: '
                         f'use a smaller size or block_size')

    # ------------------------------------------------------------------------------------------------ evaluation
    @torch.no_grad()
    def evaluate(self):
        """Validation CE per head: summed over this rank's share of the fixed windows, then over all ranks.
        Returns {'ce/<head>': nats per note, 'ce/total': the 4 note attributes, 'loss': all heads}."""
        net, heads = self.compiled, self.raw.head_names
        net.eval()
        sums = torch.zeros(len(heads), 2, dtype=torch.float64, device=self.device)
        idx = list(range(self.rank, len(self.val_set), self.world))
        m = self.micro
        for b in range(0, len(idx), m):
            items = [self.val_set[i] for i in idx[b:b + m]]
            while len(items) < m:  # pad the last batch with fully masked windows (one compiled shape)
                x, y, k = items[0]
                items.append((x, torch.full_like(y, -1), k))
            batch = tuple(torch.stack(t) for t in zip(*items))
            streams, program, cond, targets = self.to_inputs(batch)
            with self.ctx:
                parts, _ = net(*streams, program=program, cond=cond, targets=targets, sums=True)
            for i, name in enumerate(heads):
                sums[i, 0] += parts[name][0].double()
                sums[i, 1] += parts[name][1].double()
        if self.world > 1:
            dist.all_reduce(sums)
        net.train()
        out = {f'ce/{name}': (sums[i, 0] / sums[i, 1].clamp(min=1)).item() for i, name in enumerate(heads)}
        out['ce/total'] = sum(out[f'ce/{name}'] for name in STREAM_ORDER)
        out['loss'] = sum(out[f'ce/{name}'] for name in heads)
        return out

    # ------------------------------------------------------------------------------------------------ saving
    def save_resumable(self):
        state = self.optimizer.state_dict()  # every rank: Muon gathers its sharded state
        if self.master:
            ckpt_io.save_atomic(dict(model_args=ckpt_io.model_args(self.raw.config), iter_num=self.it,
                                     best_val_loss=self.best_val, config=self.cfg.to_dict(),
                                     model=self.raw.state_dict(), optimizer=state, wandb_run_id=self.wandb_id,
                                     library='musicar-train'), self.out / 'ckpt.pt')
            self.log(f'saved {self.out / "ckpt.pt"} (step {self.it})')

    def save_best(self):
        if self.master:
            ckpt_io.save_atomic(dict(model_args=ckpt_io.model_args(self.raw.config), iter_num=self.it,
                                     best_val_loss=self.best_val, config=self.cfg.to_dict(),
                                     model=ckpt_io.bf16_state(self.raw), library='musicar-train'),
                                self.out / 'model_bf16.pt')

    def write_progress(self, **values):
        if self.master:
            self.progress = {**getattr(self, 'progress', {}), **values}
            tmp = self.out / 'progress.json.tmp'
            tmp.write_text(json.dumps(dict(run_name=self.cfg.run_name, iter=self.it, max_iters=self.max_iters,
                                           best_val_loss=self.best_val, updated=time.time(), **self.progress),
                                      indent=1))
            os.replace(tmp, self.out / 'progress.json')

    # ------------------------------------------------------------------------------------------------ setup
    def setup(self):
        cfg = self.cfg
        resume_path = self.out / 'ckpt.pt'
        resume = ckpt_io.read(resume_path) if resume_path.exists() else None
        if resume is not None:
            saved = resume.get('config', {})
            changed = [k for k in DATA_KEYS if k in saved and saved[k] != getattr(cfg, k)]
            if changed:
                self.log(f"warning: {', '.join(changed)} changed since this run started: the windows after the "
                         f"resume differ from the original plan")
            if saved.get('optimizer', cfg.optimizer) != cfg.optimizer:
                raise SystemExit(f"{resume_path} was trained with optimizer={saved['optimizer']}; resume with it, or "
                                 f"start a new out_dir with init_from=finetune init_ckpt={self.out}")
        self.raw, origin = self.build_model(resume)
        mc = self.raw.config
        programs = bool(mc.n_programs)
        if programs != (cfg.instruments == 'multi'):
            self.log(f"note: the model is {'multi-instrument' if programs else 'piano-only'} "
                     f"(instruments={cfg.instruments!r} ignored)")
        T = cfg.block_size

        # data and the number of steps
        self.per_step = math.ceil(max(1, round(cfg.batch_notes / T)) / self.world) * self.world
        self.per_rank = self.per_step // self.world
        sizes = store_sizes(cfg.train_data, T, cfg.seed, cfg.min_notes, cfg.phase0, programs)
        if cfg.max_iters:
            self.max_iters = cfg.max_iters
        elif cfg.train_notes:
            self.max_iters = math.ceil(cfg.train_notes / (self.per_step * T))
        else:
            self.max_iters = math.ceil(cfg.epochs * sum(s['windows'] for s in sizes) / self.per_step)
        self.train_set = TrainWindows(cfg.train_data, cfg.train_weights, T, self.max_iters * self.per_step,
                                      cfg.seed, programs, cfg.min_notes, cfg.phase0, cfg.aug_transpose,
                                      cfg.aug_tempo, cfg.cond_dropout)
        self.val_set = ValWindows(cfg.val_data, T, cfg.eval_windows, programs, cfg.min_notes, cfg.val_short_files)
        self.warmup = cfg.warmup_iters if cfg.warmup_iters >= 0 else min(1000, max(1, self.max_iters // 20))
        self.eval_every = cfg.eval_every or max(1, self.max_iters // 50)

        # device, precision, memory
        self.raw.to(self.device)
        self.fp8 = self.use_fp8()
        if self.fp8:
            convert_fp8(self.raw.transformer.h, cache_weights=cfg.fp8_cache_weights)
            refresh_fp8_weights(self.raw)
        act = cfg.act_ckpt
        if cfg.micro_batch:
            if self.per_rank % cfg.micro_batch:
                divisors = [m for m in range(1, self.per_rank + 1) if self.per_rank % m == 0]
                raise SystemExit(f'micro_batch={cfg.micro_batch} must divide the {self.per_rank} windows per GPU per '
                                 f'step: one of {divisors} (or 0 = probe)')
            self.micro = cfg.micro_batch
        elif self.cuda:
            self.micro, act = self.probe_micro()
            if self.world > 1:  # every rank takes the smallest
                m, a = self.all_max([-self.micro, 1 if act else 0])
                self.micro, act = int(-m), (act or (-1 if a else 0))
        else:
            self.micro = self.per_rank
        self.raw.act_ckpt = act
        self.optimizer, opt_desc = build_optimizer(cfg, self.raw, self.device.type, self.world, self.rank)
        self.it, self.best_val, self.wandb_id = 0, float('inf'), None
        if resume is not None:
            self.optimizer.load_state_dict(resume['optimizer'])
            self.it, self.best_val = resume['iter_num'], resume.get('best_val_loss', float('inf'))
            self.wandb_id = resume.get('wandb_run_id')
        resume = None
        # static shapes: a micro-batch change (OOM fallback) recompiles for the new size instead of switching to a
        # dynamic-shape graph, which needs more memory
        self.compiled = torch.compile(self.raw, dynamic=False) if cfg.compile and self.cuda else self.raw
        self.net = DDP(self.compiled, device_ids=[self.device.index] if self.cuda else None,
                       gradient_as_bucket_view=True) if self.world > 1 else self.compiled

        # report
        accum = self.per_rank // self.micro
        total_notes = sum(s['notes'] for s in sizes)
        settings = dict(config=cfg.to_dict(), model_args=ckpt_io.model_args(mc), params=self.raw.num_params(),
                        origin=origin, world=self.world, windows_per_step=self.per_step, notes_per_step=self.per_step * T,
                        micro_batch=self.micro, accumulation=accum, act_ckpt=act, max_iters=self.max_iters,
                        warmup_iters=self.warmup, eval_every=self.eval_every, fp8=self.fp8, bf16=self.bf16,
                        optimizer=opt_desc, train_stores=sizes, val_windows=len(self.val_set),
                        passes=dict(zip(cfg.train_data, map(float, self.train_set.passes))))
        if self.master:
            self.out.mkdir(parents=True, exist_ok=True)
            (self.out / 'settings.json').write_text(json.dumps(settings, indent=1, default=str))
        gpu = torch.cuda.get_device_name(self.device) if self.cuda else 'CPU'
        self.log(f"model      {self.raw.num_params() / 1e6:.1f}M params, {mc.n_layer} x {mc.n_embd}, {mc.n_head} heads, "
                 f"{'multi-instrument' if programs else 'piano'}, context {T} notes; {origin}")
        for s, passes in zip(sizes, self.train_set.passes):
            self.log(f"train      {s['path']}: {s['files']:,} files, {s['notes']:,} notes, {passes:.2f} passes")
        self.log(f"val        {len(self.val_set)} windows from {', '.join(cfg.val_data)}")
        self.log(f"steps      {self.max_iters:,} x {self.per_step * T:,} notes = {self.max_iters * self.per_step * T / 1e9:.3f}B "
                 f"notes ({self.max_iters * self.per_step * T / max(total_notes, 1):.2f} x the train notes); warmup "
                 f"{self.warmup}, {cfg.lr_schedule} LR {cfg.learning_rate:g}")
        self.log(f"batch      {self.world} x {gpu} x micro {self.micro} x accumulation {accum} = {self.per_step} windows; "
                 f"act_ckpt {act}, fp8 {'on' if self.fp8 else 'off'}, compile {'on' if self.compiled is not self.raw else 'off'}, "
                 f"{'bf16' if self.bf16 else 'fp32'}")
        self.log(f"optimizer  {opt_desc}")
        if self.it:
            self.log(f"resuming   at step {self.it} from {resume_path}")

    # ------------------------------------------------------------------------------------------------ training
    def train_step(self, batches, accum):
        """Forward + backward over accum micro-batches; returns the summed metrics (GPU tensors)."""
        sums = {}
        for micro_step in range(accum):
            streams, program, cond, targets = self.to_inputs(next(batches))
            if self.world > 1:
                self.net.require_backward_grad_sync = micro_step == accum - 1
            with self.ctx:
                parts, loss = self.net(*streams, program=program, cond=cond, targets=targets)
            (loss / accum).backward()
            sums['loss'] = sums.get('loss', 0.0) + loss.detach() / accum
            for name, v in parts.items():
                sums[f'ce/{name}'] = sums.get(f'ce/{name}', 0.0) + v / accum
        return sums

    def step(self, batches):
        """One optimizer step (the caller sets the LR). Single GPU: a CUDA OOM in forward / backward shrinks the
        micro-batch and redoes the step. Returns (summed metrics, the batch iterator to go on with)."""
        while True:
            try:
                sums = self.train_step(batches, self.per_rank // self.micro)
            except torch.OutOfMemoryError:
                if not (self.cfg.oom_fallback and self.world == 1):
                    raise
                sums = None
            if sums is not None:
                break
            batches = self.after_oom()  # outside the except block: the failed step's tensors are freed
        if self.cfg.grad_clip:
            torch.nn.utils.clip_grad_norm_(self.raw.parameters(), self.cfg.grad_clip)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        if self.fp8 and self.cfg.fp8_cache_weights:
            refresh_fp8_weights(self.raw)
        return sums, batches

    def request_stop(self, signum, frame):
        if self.stop:
            raise KeyboardInterrupt
        self.log(f'signal {signum}: saving ckpt.pt after this step, then exiting (again = stop now)')
        self.stop.append(signum)

    def train(self):
        """Returns True when it trained to the end now."""
        cfg = self.cfg
        if self.it >= self.max_iters:
            self.log(f'already done: step {self.it} of {self.max_iters} (raise max_iters to continue)')
            return False
        if cfg.bench_steps:
            self.bench()
            return False
        if cfg.wandb and self.master:
            import wandb
            wandb.init(project=cfg.wandb_project, name=cfg.run_name, config=cfg.to_dict(),
                       id=self.wandb_id, resume='allow' if self.wandb_id else None)
            self.wandb_id = wandb.run.id
            wandb.define_metric('iter')
            wandb.define_metric('*', step_metric='iter')
        signal.signal(signal.SIGTERM, self.request_stop)
        signal.signal(signal.SIGINT, self.request_stop)
        log_every = max(1, min(50, self.max_iters // 20))
        check_every = 1 if self.world == 1 else 10  # stop / save checks: a GPU sync on several GPUs
        batches = self.loader(self.it, self.micro)
        t_start = last_save = t_log = time.time()
        step_time, train_sums, n_sums, n_logs, val = None, {}, 0, 0, {}
        while True:
            if self.it % self.eval_every == 0 or self.it == self.max_iters:
                t_eval = time.time()
                val = self.evaluate()
                best = val['loss'] < self.best_val
                if best:
                    self.best_val = val['loss']
                    self.save_best()
                heads = ' '.join(f"{n} {val[f'ce/{n}']:.3f}" for n in self.raw.head_names)
                self.log(f"eval {self.it}: val {val['loss']:.4f} (ce/total {val['ce/total']:.4f}; {heads})"
                         + (' best' if best else ''))
                if cfg.wandb and self.master:
                    import wandb
                    wandb.log({'iter': self.it, **{f'val/{k}': v for k, v in val.items()}})
                t_log += time.time() - t_eval  # step times without the evaluation
            if self.it == self.max_iters:
                break
            lr = lr_at(self.it, cfg, self.warmup, self.max_iters)
            set_lr(self.optimizer, lr)
            sums, batches = self.step(batches)
            self.it += 1
            for k, v in sums.items():
                train_sums[k] = train_sums.get(k, 0.0) + v
            n_sums += 1
            if self.it % log_every == 0 or self.it == self.max_iters:
                loss = (train_sums['loss'] / n_sums).item()  # one sync per log line
                now = time.time()
                dt, t_log = (now - t_log) / n_sums, now
                n_logs += 1
                step_time = dt if n_logs <= 2 else 0.7 * step_time + 0.3 * dt  # the first interval holds the compile
                nps = self.per_step * cfg.block_size / step_time
                eta = (self.max_iters - self.it) * step_time
                mem = torch.cuda.max_memory_allocated(self.device) / 2 ** 30 if self.cuda else 0.0
                self.log(f"step {self.it}/{self.max_iters} | loss {loss:.4f} | lr {lr:.2e} | {dt * 1000:.0f} ms | "
                         f"{nps:,.0f} notes/s | {mem:.1f} GB | eta {duration(eta)}")
                self.write_progress(loss=loss, val_loss=val.get('loss'), lr=lr, step_ms=dt * 1000, notes_per_s=nps,
                                    eta_h=eta / 3600, gpu_gb=mem, done=False)
                if cfg.wandb and self.master:
                    import wandb
                    wandb.log({'iter': self.it, 'lr': lr, 'notes_per_s': nps,
                               **{f'train/{k}': (v / n_sums).item() for k, v in train_sums.items()}})
                train_sums, n_sums = {}, 0
            if self.it % check_every and self.it < self.max_iters:
                continue
            now = time.time()
            due, stop, out_of_time = self.all_max([
                float(now - last_save > 60 * cfg.ckpt_every_min), float(bool(self.stop)),
                float(cfg.max_minutes > 0 and now - t_start > 60 * cfg.max_minutes)])
            if (due or stop or out_of_time) and self.it < self.max_iters:
                self.save_resumable()
                last_save = time.time()
                if stop:
                    self.log('stopped; the same command resumes')
                    raise SystemExit(143)
                if out_of_time:
                    self.log(f'max_minutes={cfg.max_minutes:g} reached at step {self.it} of {self.max_iters}; '
                             f'the same command resumes')
                    raise SystemExit(0)
        self.save_resumable()
        self.write_progress(val_loss=val.get('loss'), eta_h=0.0, done=True)
        self.log(f"done: {self.max_iters} steps in {duration(time.time() - t_start)}; best val {self.best_val:.4f}"
                 f" -> {self.out / 'model_bf16.pt'}")
        if cfg.wandb and self.master:
            import wandb
            wandb.finish()
        return True

    def after_oom(self):
        """Single GPU: a CUDA OOM halves the micro-batch (then checkpoints every block); the step is redone."""
        self.optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        smaller = [m for m in range(self.micro - 1, 0, -1) if self.per_rank % m == 0 and m <= self.micro // 2]
        if smaller:
            self.micro = smaller[0]
        elif self.raw.act_ckpt != -1:
            self.raw.act_ckpt = -1
        else:
            raise SystemExit('CUDA out of memory with micro_batch 1 and activation checkpointing of every block')
        self.log(f'CUDA OOM at step {self.it}: micro_batch {self.micro}, act_ckpt {self.raw.act_ckpt}; redoing the step')
        return self.loader(self.it, self.micro)

    def bench(self):
        """bench_steps timed steps after 3 warm-up steps (compile); prints one BENCH line; saves nothing."""
        cfg = self.cfg
        batches = self.loader(self.it, self.micro)
        for i in range(3 + cfg.bench_steps):
            if i == 3:
                if self.cuda:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats(self.device)
                t0 = time.time()
            set_lr(self.optimizer, lr_at(self.it + i, cfg, self.warmup, self.max_iters))
            sums, batches = self.step(batches)
        loss = sums['loss'].item()
        dt = (time.time() - t0) / cfg.bench_steps
        mem = torch.cuda.max_memory_allocated(self.device) / 2 ** 30 if self.cuda else 0.0
        self.log(f"BENCH notes_per_s={self.per_step * cfg.block_size / dt:.0f} step_ms={dt * 1000:.0f} "
                 f"micro_batch={self.micro} act_ckpt={self.raw.act_ckpt} fp8={int(self.fp8)} world={self.world} "
                 f"peak_gb={mem:.2f} loss={loss:.4f} max_iters={self.max_iters} "
                 f"hours={self.max_iters * dt / 3600:.2f}")

    def sample(self):
        """Rank 0: the final weights continue the opening of the first validation window -> out_dir/sample.mid."""
        from musicar_train.sampling import generate, row_to_midi
        try:
            dtype = torch.bfloat16 if self.bf16 else torch.float32
            model = GPT(ckpt_io.model_config(ckpt_io.model_args(self.raw.config), dropout=0.0))
            model.load_state_dict(ckpt_io.bf16_state(self.raw))
            del self.optimizer, self.net, self.compiled
            self.raw = None
            torch.cuda.empty_cache() if self.cuda else None
            model = model.eval().to(self.device, dtype)
            x, _, _ = self.val_set[0]
            n = min(64, len(x) - 1) + 1
            streams = [x[:n, j][None].to(self.device) for j in range(4)]
            program = x[:n, 4][None].to(self.device) if model.config.n_programs else None
            cond = None
            if model.config.cond_inst or model.config.n_density:
                inst, _ = window_conditions(streams[0], streams[3], program, model.config.n_programs,
                                            model.config.n_density or 16)
                cond = (inst, torch.zeros(1, dtype=torch.long, device=self.device))
            torch.manual_seed(self.cfg.seed)
            result = generate(model, streams, 512, programs=program, cond=cond)
            row_to_midi(result, 0, 1).write(str(self.out / 'sample.mid'))
            self.log(f"sample     {self.out / 'sample.mid'} (64 validation notes + up to 512 new)")
        except Exception as e:  # noqa: BLE001  (the run itself is done and saved)
            self.log(f'sample failed: {type(e).__name__}: {e}')


def main(argv):
    cfg = load_config(argv)
    run = Run(cfg)
    try:
        run.setup()
        trained = run.train()
        if run.world > 1:
            dist.barrier()
        if cfg.sample_at_end and trained and run.master:
            run.sample()
    finally:
        if run.world > 1 and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    main(sys.argv[1:])
