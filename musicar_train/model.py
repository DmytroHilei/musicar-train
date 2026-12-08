"""The musicar model: a decoder-only transformer over compound note tokens (nanoGPT-style trunk, Karpathy 2022).

Input: one position per note. The 4 note attributes (+ the instrument) are embedded and summed into one vector.
Output: CascadeHeads factorizes the next note with the chain rule,
    P(dt | h) P(program | h, dt) P(pitch | h, dt, program) P(duration | ...) P(velocity | ...),
each head reading the trunk state plus the embeddings of the attributes already decided (the true ones in
training, the sampled ones in generation).

Parameter names match the research repo's GPT, so the released models (musicar-L, -S, -S-piano) load as they are.
"""

import math
from dataclasses import dataclass
from functools import partial

import torch
import torch.nn as nn
import torch.utils.checkpoint
from torch.nn import functional as F

CASCADE_ORDER = ('delta_time', 'pitch', 'duration', 'velocity')
CASCADE_ORDER_PROGRAMS = ('delta_time', 'program', 'pitch', 'duration', 'velocity')
STREAM_ORDER = ('pitch', 'velocity', 'duration', 'delta_time')   # input / target streams; 'program' after them


@dataclass
class ModelConfig:
    block_size: int = 2048
    pitch_size: int = 130          # 128 pitches + BOS + EOS
    velocity_size: int = 32
    duration_size: int = 512
    delta_time_size: int = 512
    n_layer: int = 14
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = False
    label_smoothing: float = 0.0
    cond_emb_init_std: float = 0.5  # cascade condition embeddings: h after ln_f has ~unit scale
    cond_inst: bool = False         # + the window's instrument set (multi-hot, zero-init)
    n_density: int = 0              # + the window's notes/s level (16 = 15 levels + none, zero-init)
    n_programs: int = 0             # 129 = multi-instrument (GM programs + drums), 0 = piano
    pos_emb: str = 'rope'           # 'rope' | 'learned'
    rope_base: float = 10000.0
    norm: str = 'rmsnorm'           # trunk norm: 'rmsnorm' | 'layernorm'
    mlp: str = 'swiglu'             # 'swiglu' (8/3 x, rounded to 64) | 'gelu' (4 x)
    qk_norm: bool = True


class LayerNorm(nn.Module):
    def __init__(self, features, bias, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(features))
        self.bias = nn.Parameter(torch.zeros(features)) if bias else None
        self.eps = eps

    def forward(self, x):
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, self.eps)


class RMSNorm(nn.Module):
    def __init__(self, features, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(features))
        self.eps = eps

    def forward(self, x):
        return F.rms_norm(x, self.weight.shape, self.weight, self.eps)


def block_norm(config):
    return RMSNorm(config.n_embd) if config.norm == 'rmsnorm' else LayerNorm(config.n_embd, config.bias)


def rope_tables(positions, head_size, base):
    """RoPE cos / sin (T, head_size) for the rotate-half layout (Su et al. 2021)."""
    inv_freq = base ** (-torch.arange(0, head_size, 2, dtype=torch.float32, device=positions.device) / head_size)
    angles = positions.float()[:, None] * inv_freq[None, :]
    angles = torch.cat([angles, angles], dim=-1)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    x1, x2 = x.chunk(2, dim=-1)
    return x * cos.to(x.dtype) + torch.cat([-x2, x1], dim=-1) * sin.to(x.dtype)


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head, self.n_embd = config.n_head, config.n_embd
        self.head_size = config.n_embd // config.n_head
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.dropout = config.dropout
        self.q_norm = RMSNorm(self.head_size) if config.qk_norm else None
        self.k_norm = RMSNorm(self.head_size) if config.qk_norm else None

    def forward(self, x, cache=None, layer=0, rope=None):
        """cache (generation): a KVCache. T > 1 = prefill from slot 0; T == 1 = one note at slot cache.pos, attending
        to every filled slot (static shapes, so the step can be captured in a CUDA graph)."""
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        q = q.view(B, T, self.n_head, self.head_size).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_size).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_size).transpose(1, 2)
        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        if rope is not None:
            q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        causal, mask = True, None
        if cache is not None:
            ck, cv = cache.k[layer], cache.v[layer]
            if T > 1:
                ck[:, :, :T] = k
                cv[:, :, :T] = v
            else:
                ck.index_copy_(2, cache.pos, k.to(ck.dtype))
                cv.index_copy_(2, cache.pos, v.to(cv.dtype))
                k, v, causal, mask = ck, cv, False, cache.mask
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal,
                                           dropout_p=self.dropout if self.training else 0)
        return self.resid_dropout(self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C)))


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.dropout(self.c_proj(F.gelu(self.c_fc(x))))


class SwiGLU(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden = (8 * config.n_embd // 3 + 63) // 64 * 64
        self.c_fc = nn.Linear(config.n_embd, hidden, bias=config.bias)
        self.c_gate = nn.Linear(config.n_embd, hidden, bias=config.bias)
        self.c_proj = nn.Linear(hidden, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.dropout(self.c_proj(F.silu(self.c_gate(x)) * self.c_fc(x)))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = block_norm(config)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = block_norm(config)
        self.mlp = SwiGLU(config) if config.mlp == 'swiglu' else MLP(config)

    def forward(self, x, cache=None, layer=0, rope=None):
        x = x + self.attn(self.ln_1(x), cache, layer, rope)
        return x + self.mlp(self.ln_2(x))


class ResidualHead(nn.Module):
    """out(LN(z + MLP(LN(z)))): a direct linear path from z plus a small MLP that mixes in the conditioning."""

    def __init__(self, C, vocab, bias):
        super().__init__()
        self.ln = LayerNorm(C, bias)
        self.c_fc = nn.Linear(C, C, bias=bias)
        self.c_proj = nn.Linear(C, C, bias=bias)
        self.ln_out = LayerNorm(C, bias)
        self.out = nn.Linear(C, vocab, bias=False)

    def forward(self, z):
        z = z + self.c_proj(F.gelu(self.c_fc(self.ln(z))))
        return self.out(self.ln_out(z))


class CascadeHeads(nn.Module):
    def __init__(self, config):
        super().__init__()
        sizes = dict(pitch=config.pitch_size, velocity=config.velocity_size, duration=config.duration_size,
                     delta_time=config.delta_time_size, program=config.n_programs)
        self.order = CASCADE_ORDER_PROGRAMS if config.n_programs else CASCADE_ORDER
        # the last attribute is never a condition: no embedding
        self.cond_emb = nn.ModuleDict({name: nn.Embedding(sizes[name], config.n_embd) for name in self.order[:-1]})
        self.heads = nn.ModuleDict({name: ResidualHead(config.n_embd, sizes[name], config.bias) for name in self.order})

    def forward(self, h, targets):
        logits, cond = {}, h
        for name in self.order:
            logits[name] = self.heads[name](cond)
            if name in self.cond_emb:
                cond = cond + self.cond_emb[name](targets[name].clamp(min=0))
        return logits

    def sample(self, h, sample_fn):
        out, cond = {}, h
        for name in self.order:
            out[name] = sample_fn(self.heads[name](cond), name)
            if name in self.cond_emb:
                cond = cond + self.cond_emb[name](out[name])
        return out


class MusicEmbeddings(nn.Module):
    """4 embeddings of n_embd / 4 each, concatenated and projected."""

    def __init__(self, config):
        super().__init__()
        e = config.n_embd // 4
        self.pitch = nn.Embedding(config.pitch_size, e)
        self.velocity = nn.Embedding(config.velocity_size, e)
        self.duration = nn.Embedding(config.duration_size, e)
        self.delta_time = nn.Embedding(config.delta_time_size, e)
        self.proj = nn.Linear(config.n_embd, config.n_embd)

    def forward(self, pitch, velocity, duration, delta_time):
        return self.proj(torch.cat([self.pitch(pitch), self.velocity(velocity), self.duration(duration),
                                    self.delta_time(delta_time)], dim=-1))


class KVCache:
    """Preallocated keys / values of all layers (generation). pos = slot of the next one-note step (a device tensor,
    read by a captured CUDA graph at replay); mask = the slots that step may attend to."""

    def __init__(self, n_layer, batch, n_head, size, head_size, device, dtype):
        shape = (n_layer, batch, n_head, size, head_size)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.pos = torch.zeros(1, dtype=torch.long, device=device)
        self.slots = torch.arange(size, device=device)
        self.mask = torch.zeros(1, 1, 1, size, dtype=torch.bool, device=device)


def _keep_attention(ctx, op, *args, **kwargs):
    """Selective activation checkpointing: checkpointed blocks keep the attention output, recompute the rest."""
    from torch.utils.checkpoint import CheckpointPolicy
    keep = op in {getattr(torch.ops.aten, n).default for n in (
        '_scaled_dot_product_flash_attention', '_scaled_dot_product_cudnn_attention',
        '_scaled_dot_product_efficient_attention') if hasattr(torch.ops.aten, n)}
    return CheckpointPolicy.MUST_SAVE if keep else CheckpointPolicy.PREFER_RECOMPUTE


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.act_ckpt = 0  # training only: the first act_ckpt blocks (-1 = all) recompute their forward in backward
        assert config.pos_emb in ('rope', 'learned'), config.pos_emb
        self.transformer = nn.ModuleDict(dict(
            music_embeddings=MusicEmbeddings(config),
            drop=nn.Dropout(config.dropout),
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f=block_norm(config),
        ))
        if config.pos_emb == 'learned':
            self.transformer['wpe'] = nn.Embedding(config.block_size, config.n_embd)
        if config.cond_inst:
            assert config.n_programs, 'cond_inst needs n_programs'
            self.transformer['cond_inst'] = nn.Linear(config.n_programs, config.n_embd, bias=False)
        if config.n_density:
            self.transformer['cond_density'] = nn.Embedding(config.n_density, config.n_embd)
        if config.n_programs:
            self.transformer['program'] = nn.Embedding(config.n_programs, config.n_embd)
        self.cascade = CascadeHeads(config)

        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith('c_proj.weight'):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))
        for emb in self.cascade.cond_emb.values():
            nn.init.normal_(emb.weight, mean=0.0, std=config.cond_emb_init_std)
        for name in ('program', 'cond_inst', 'cond_density'):  # zero: they start with no effect
            if name in self.transformer:
                nn.init.zeros_(self.transformer[name].weight)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if getattr(module, 'bias', None) is not None:
                nn.init.zeros_(module.bias)

    @property
    def head_names(self):
        """The predicted attributes in target order: STREAM_ORDER (+ 'program')."""
        return STREAM_ORDER + (('program',) if self.config.n_programs else ())

    def encode(self, pitch, velocity, duration, delta_time, program=None, cond=None, cache=None):
        """Notes (B, T) -> hidden states after ln_f (B, T, C). cache: None = plain forward; a KVCache with T > 1 =
        prefill from slot 0, T == 1 = one step at cache.pos. program (B, T): instrument per note (multi models).
        cond: (instrument multi-hot (B, n_programs), density level (B,)); None = 'none' (as trained)."""
        b, t = pitch.size()
        assert t <= self.config.block_size, f'{t} notes > block_size {self.config.block_size}'
        step = cache is not None and t == 1
        if step:
            pos = cache.pos
            cache.mask.copy_((cache.slots <= cache.pos).view(1, 1, 1, -1))
        else:
            pos = torch.arange(t, dtype=torch.long, device=pitch.device)
        x = self.transformer.music_embeddings(pitch, velocity, duration, delta_time)
        rope = None
        if self.config.pos_emb == 'rope':
            rope = rope_tables(pos, self.config.n_embd // self.config.n_head, self.config.rope_base)
        else:
            x = x + self.transformer.wpe(pos)
        if self.config.n_programs:
            x = x + self.transformer['program'](program)
        if cond is not None:
            inst, density = cond
            if self.config.cond_inst:
                x = x + self.transformer['cond_inst'](inst.to(x.dtype)).unsqueeze(1)
            if self.config.n_density:
                x = x + self.transformer['cond_density'](density).unsqueeze(1)
        elif self.config.n_density:  # 'none': the empty instrument set adds 0, density level 0 its row
            x = x + self.transformer['cond_density'](torch.zeros(b, dtype=torch.long, device=x.device)).unsqueeze(1)
        x = self.transformer.drop(x)
        n_ckpt = len(self.transformer.h) if self.act_ckpt < 0 else self.act_ckpt
        for i, block in enumerate(self.transformer.h):
            if i < n_ckpt and self.training and cache is None and torch.is_grad_enabled():
                from torch.utils.checkpoint import create_selective_checkpoint_contexts
                x = torch.utils.checkpoint.checkpoint(
                    block, x, None, i, rope, use_reentrant=False,
                    context_fn=partial(create_selective_checkpoint_contexts, _keep_attention))
            else:
                x = block(x, cache, i, rope)
        return self.transformer.ln_f(x)

    def forward(self, pitch, velocity, duration, delta_time, program=None, cond=None, targets=None, sums=False):
        """targets: one (B, T) tensor per head in head_names order, -1 = ignore. Returns (parts, loss):
        loss = the sum of the per-head CE means (with label smoothing), what training minimizes; parts = head ->
        CE mean without label smoothing (detached), or with sums=True head -> (CE sum, number of targets)."""
        x = self.encode(pitch, velocity, duration, delta_time, program=program, cond=cond)
        tgt = dict(zip(self.head_names, targets))
        logits = self.cascade(x, tgt)
        loss, parts = 0.0, {}
        for name in self.head_names:
            lg = logits[name].view(-1, logits[name].size(-1))
            t = tgt[name].reshape(-1)
            n_valid = (t != -1).sum().clamp(min=1)  # 0 targets (a drums-only window's durations) -> CE 0, no NaN
            loss = loss + F.cross_entropy(lg, t, ignore_index=-1, label_smoothing=self.config.label_smoothing,
                                          reduction='sum') / n_valid
            with torch.no_grad():
                ce = F.cross_entropy(lg.float(), t, ignore_index=-1, reduction='sum')
                parts[name] = (ce, (t != -1).sum()) if sums else ce / n_valid
        return parts, loss

    def num_params(self):
        return sum(p.numel() for p in self.parameters())
