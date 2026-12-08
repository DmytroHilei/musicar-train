"""Optimizers and the LR schedule.

NorMuon (default; Li et al. 2025) / Muon (Keller Jordan 2024) for the 2D matrices inside the transformer blocks,
AdamW for everything else (embeddings, heads, norms). Muon orthogonalizes the momentum of each matrix with a quintic
Newton-Schulz iteration; NorMuon then divides each output row by the root of an EMA of its mean square and rescales
the update to RMS 0.2, AdamW's typical update size, so both share one learning rate and weight decay (Moonlight
scaling, 0.2 sqrt(max(rows, cols)), for plain Muon).

On several GPUs every rank has the same averaged gradients (DDP). Instead of each rank orthogonalizing every matrix,
each matrix has one owner rank: the owner keeps its momentum, computes its update, and the updates are gathered so
every rank applies all of them. Same result as one GPU; the Newton-Schulz work is split across the ranks.
"""

import inspect
import math

import torch
import torch.distributed as dist


@torch.no_grad()
def zeropower_via_newtonschulz5(G, steps=5):
    """Approximate U V^T of G (batched over the first dim) with Keller Jordan's quintic iteration, in bf16."""
    X = G.bfloat16()
    transposed = G.size(-2) > G.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = -4.7750 * A + 2.0315 * A @ A
        X = 3.4445 * X + B @ X
    return X.mT if transposed else X


class Muon(torch.optim.Optimizer):
    """Muon / NorMuon over a list of 2D parameters (all of them must receive gradients every step).

    Same-shaped matrices run Newton-Schulz together as one batched matmul, at most chunk of them per rank at a time
    (caps the temporary memory), spread evenly over the ranks. momentum_dtype=torch.bfloat16 halves the state.
    world / rank: the data-parallel group."""

    def __init__(self, params, lr=1e-3, momentum=0.95, weight_decay=0.1, normuon=True, normuon_beta2=0.95,
                 ns_steps=5, momentum_dtype=None, chunk=8, compile_ns=False, world=1, rank=0):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay, ns_steps=ns_steps))
        self.normuon, self.normuon_beta2 = normuon, normuon_beta2
        self.momentum_dtype, self.chunk, self.world, self.rank = momentum_dtype, chunk, world, rank
        self.ns = torch.compile(zeropower_via_newtonschulz5) if compile_ns else zeropower_via_newtonschulz5
        # rounds: per group, same-shaped params in order, world x k of them per round (k = chunk, or fewer so every
        # rank gets some); within a round rank r owns params [r * k, (r + 1) * k)
        self.rounds, self.owner = [], {}
        for gi, group in enumerate(self.param_groups):
            by_shape = {}
            for p in group['params']:
                by_shape.setdefault(tuple(p.shape), []).append(p)
            for shape, ps in by_shape.items():
                k = min(chunk, -(-len(ps) // world))
                for c in range(0, len(ps), world * k):
                    block = ps[c:c + world * k]
                    self.rounds.append((gi, shape, block, k))
                    for i, p in enumerate(block):
                        self.owner[p] = i // k

    def _update(self, params, group, shape):
        """Momentum step and orthogonalized update of the params this rank owns: ((k, rows, cols) tensor, scale)."""
        bufs, grads = [], []
        for p in params:
            if p.grad is None:
                raise RuntimeError('Muon: every matrix needs a gradient each step (frozen ones belong outside it)')
            state = self.state[p]
            dtype = self.momentum_dtype or p.grad.dtype
            if 'momentum_buffer' not in state:
                state['momentum_buffer'] = torch.zeros_like(p.grad, dtype=dtype)
            elif state['momentum_buffer'].dtype != dtype:  # load_state_dict casts state to the param dtype
                state['momentum_buffer'] = state['momentum_buffer'].to(dtype)
            bufs.append(state['momentum_buffer'])
            grads.append(p.grad)
        torch._foreach_mul_(bufs, group['momentum'])
        torch._foreach_add_(bufs, grads)
        g = torch.stack([gr.add(buf, alpha=group['momentum']).bfloat16() for gr, buf in zip(grads, bufs)])  # Nesterov
        update = self.ns(g, steps=group['ns_steps'])
        if not self.normuon:
            return update, 0.2 * max(shape) ** 0.5  # Moonlight scale
        u = update.float()
        for p in params:
            if 'neuron_v' not in self.state[p]:
                self.state[p]['neuron_v'] = torch.zeros(shape[0], device=p.device)
        vs = [self.state[p]['neuron_v'] for p in params]
        torch._foreach_lerp_(vs, list(u.square().mean(-1).unbind(0)), 1 - self.normuon_beta2)
        u = u / (torch.stack(vs).sqrt() + 1e-8).unsqueeze(-1)
        return u * (0.2 * (shape[0] * shape[1]) ** 0.5 / u.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-12)), 1.0

    @torch.no_grad()
    def step(self):
        for gi, shape, block, k in self.rounds:
            group = self.param_groups[gi]
            mine = [p for p in block if self.owner[p] == self.rank]
            scale = 1.0 if self.normuon else 0.2 * max(shape) ** 0.5
            if self.world == 1:
                updates = list(self._update(block, group, shape)[0].unbind(0))
            else:
                own = self._update(mine, group, shape)[0] if mine else None
                dtype = torch.float32 if self.normuon else torch.bfloat16
                send = torch.zeros(k, *shape, device=block[0].device, dtype=dtype)
                if own is not None:
                    send[:len(mine)] = own.to(dtype)
                recv = torch.empty(self.world, k, *shape, device=send.device, dtype=dtype)
                dist.all_gather(list(recv.unbind(0)), send)
                updates = [recv[i // k, i % k] for i in range(len(block))]
            torch._foreach_mul_(block, 1 - group['lr'] * group['weight_decay'])
            torch._foreach_add_(block, [u.to(p.dtype) for u, p in zip(updates, block)], alpha=-group['lr'] * scale)

    def state_dict(self):
        """The full state on every rank (owners broadcast theirs), so a checkpoint loads on any number of GPUs."""
        sd = super().state_dict()
        if self.world == 1:
            return sd
        ids = {p: i for i, p in enumerate(p for g in self.param_groups for p in g['params'])}
        stepped = any(self.state[p] for p in self.owner if self.owner[p] == self.rank)
        flag = torch.tensor([int(stepped)], device=next(iter(self.owner)).device)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        if not flag.item():
            return sd
        for p, owner in self.owner.items():
            full = {}
            for key, shape, dtype in (('momentum_buffer', p.shape, self.momentum_dtype or p.dtype),
                                      ('neuron_v', (p.shape[0],), torch.float32)):
                if key == 'neuron_v' and not self.normuon:
                    continue
                t = self.state[p][key] if owner == self.rank else torch.empty(shape, dtype=dtype, device=p.device)
                t = t.to(dtype).contiguous()
                dist.broadcast(t, src=owner)
                full[key] = t
            sd['state'][ids[p]] = full
        return sd

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        for p, owner in self.owner.items():  # keep only the state of the matrices this rank owns
            if owner != self.rank:
                self.state.pop(p, None)


class CombinedOptimizer:
    """Several optimizers stepped as one (param_groups exposed for the LR schedule)."""

    def __init__(self, *optimizers):
        self.optimizers = optimizers

    @property
    def param_groups(self):
        return [g for opt in self.optimizers for g in opt.param_groups]

    def step(self):
        for opt in self.optimizers:
            opt.step()

    def zero_grad(self, set_to_none=True):
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return [opt.state_dict() for opt in self.optimizers]

    def load_state_dict(self, states):
        for opt, s in zip(self.optimizers, states):
            opt.load_state_dict(s)


def param_groups(model, weight_decay, muon=False):
    """(muon matrices, AdamW groups): block matrices to Muon (if muon); weight decay on the other 2D tensors except
    the cascade's condition embeddings (they must stay at the scale of the trunk state); none on 1D tensors."""
    muon_ids = {id(p) for p in model.transformer.h.parameters() if p.dim() == 2} if muon else set()
    matrices, decay, nodecay = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if id(p) in muon_ids:
            matrices.append(p)
        elif p.dim() >= 2 and 'cond_emb' not in name:
            decay.append(p)
        else:
            nodecay.append(p)
    groups = [g for g in ({'params': decay, 'weight_decay': weight_decay}, {'params': nodecay, 'weight_decay': 0.0})
              if g['params']]
    return matrices, groups


def build_optimizer(cfg, model, device_type, world=1, rank=0):
    betas = (cfg.beta1, cfg.beta2)
    fused = dict(fused=True) if device_type == 'cuda' and 'fused' in inspect.signature(torch.optim.AdamW).parameters \
        else {}
    if cfg.optimizer in ('normuon', 'muon'):
        matrices, groups = param_groups(model, cfg.weight_decay, muon=True)
        adamw = torch.optim.AdamW(groups, lr=cfg.learning_rate, betas=betas, **fused)
        muon = Muon(matrices, lr=cfg.learning_rate, momentum=cfg.muon_momentum, weight_decay=cfg.weight_decay,
                    normuon=cfg.optimizer == 'normuon', momentum_dtype=torch.bfloat16 if cfg.muon_bf16 else None,
                    compile_ns=cfg.compile and device_type == 'cuda', world=world, rank=rank)
        n_m, n_a = sum(p.numel() for p in matrices), sum(p.numel() for g in groups for p in g['params'])
        return CombinedOptimizer(muon, adamw), f"{'NorMuon' if muon.normuon else 'Muon'} {n_m / 1e6:.1f}M + AdamW {n_a / 1e6:.1f}M params"
    _, groups = param_groups(model, cfg.weight_decay)
    if cfg.optimizer == 'adamw8bit':
        try:
            from torchao.optim import AdamW8bit
        except ImportError as e:
            raise SystemExit("optimizer='adamw8bit' needs torchao (pip install torchao), or use 'adamw'") from e
        return AdamW8bit(groups, lr=cfg.learning_rate, betas=betas), 'AdamW (8-bit states)'
    return torch.optim.AdamW(groups, lr=cfg.learning_rate, betas=betas, **fused), 'AdamW'


def lr_at(it, cfg, warmup, max_iters):
    """Linear warmup, then WSD (constant, then a 1 - sqrt cooldown to min_lr over the last cooldown_frac; Hägele et
    al. 2024) or cosine to min_lr at max_iters."""
    if it < warmup:
        return cfg.learning_rate * (it + 1) / (warmup + 1)
    if cfg.lr_schedule == 'wsd':
        start = max_iters - int(cfg.cooldown_frac * max_iters)
        if it < start:
            return cfg.learning_rate
        progress = min(1.0, (it - start) / max(1, max_iters - start))
        return cfg.min_lr + (1 - math.sqrt(progress)) * (cfg.learning_rate - cfg.min_lr)
    ratio = min(1.0, (it - warmup) / max(1, max_iters - warmup))
    return cfg.min_lr + 0.5 * (1.0 + math.cos(math.pi * ratio)) * (cfg.learning_rate - cfg.min_lr)


def set_lr(optimizer, lr):
    for group in optimizer.param_groups:
        if torch.is_tensor(group['lr']):  # torchao optimizers keep lr as a tensor
            group['lr'].fill_(lr)
        else:
            group['lr'] = lr
