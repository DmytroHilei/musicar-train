"""Generation: batched sampling with a KV cache (and a CUDA-graph one-note step on GPUs).

A simpler copy of the research repo's sampler: same note-by-note procedure, so the same model gives the same kind of
output, without its text / section / length controls.
"""

import torch
from torch.nn import functional as F

from musicar_train.data import window_conditions
from musicar_train.model import KVCache, STREAM_ORDER
from musicar_train.tokenizer import BOS_PITCH, DRUM_PROGRAM, EOS_PITCH, N_PROGRAMS, read_midi, tokenize

_SIDE_STREAMS = {}  # one side stream per device for graph capture (cuBLAS keeps a workspace per stream)


def prompt_rows(model, midi=None, n_notes=64, rows=1, cond_instruments='prompt', device='cpu'):
    """generate()'s inputs: 4 streams (rows, T), programs (rows, T) or None, cond or None. The prompt is BOS + the
    first n_notes notes of `midi` (a path or PrettyMIDI), or BOS alone without one. Models without BOS (pitch_size
    128, like musicar-S-piano) get the notes alone, or one middle C without a prompt. cond_instruments (models trained
    with instrument conditions): 'prompt' = the prompt's own instrument set, 'none', or a list of GM programs
    (128 = drums) for the band to condition on."""
    cfg = model.config
    multi = bool(cfg.n_programs)
    if midi is not None:
        out = tokenize(read_midi(midi), multi=multi)
        tokens, programs = out if multi else (out, None)
        tokens = tokens[:n_notes]
        if not len(tokens):
            raise ValueError(f'{midi}: no notes')
        tok = torch.as_tensor(tokens, dtype=torch.long)
        prog = torch.as_tensor(programs[:n_notes], dtype=torch.long) if multi else None
    else:
        tok = torch.zeros(0, 4, dtype=torch.long)
        prog = torch.zeros(0, dtype=torch.long) if multi else None
    if cfg.pitch_size > BOS_PITCH:
        lead = torch.tensor([[BOS_PITCH, 0, 0, 0]])
    else:
        lead = torch.tensor([[60, 20, 25, 0]]) if not len(tok) else torch.zeros(0, 4, dtype=torch.long)
    tok = torch.cat([lead, tok]).to(device)
    streams = tuple(tok[:, j].expand(rows, -1).contiguous() for j in range(4))
    programs = None
    if multi:
        prog = torch.cat([torch.zeros(len(lead), dtype=torch.long), prog])
        programs = prog.to(device).expand(rows, -1).contiguous()
    if not (cfg.cond_inst or cfg.n_density):
        return streams, programs, None
    inst, _ = window_conditions(streams[0], streams[3], programs, cfg.n_programs, cfg.n_density or 16)
    if cond_instruments == 'none' or (cond_instruments == 'prompt' and midi is None):
        inst = torch.zeros_like(inst)
    elif cond_instruments != 'prompt':
        inst = torch.zeros_like(inst)
        inst[:, list(cond_instruments)] = 1.0
    density = torch.zeros(rows, dtype=torch.long, device=device)  # 'none': the model's own pace
    return streams, programs, (inst, density)


@torch.no_grad()
def generate(model, streams, max_new, programs=None, cond=None, temperature=0.9, top_k=None, top_p=None, min_p=None,
             program=None, allowed_programs=None, program_temperature=None, min_new=0, slide=None, cuda_graph=True):
    """Continue B prompt rows (4 streams (B, T) with BOS first, same T) by max_new notes. Returns 5 tensors
    (pitch, velocity, duration, delta_time, program), each (B, T + max_new); a row ends at its first EOS (rows keep
    running after it: cut there, see piece_end).
    program: multi-instrument models: None = the instrument head picks the instrument of every note (within
      allowed_programs if given, like [0, 33, 128]); an int = every new note is played by that instrument.
    program_temperature: temperature of the instrument choice only (default: temperature).
    temperature / top_k / top_p / min_p: the usual truncations, applied to every attribute.
    min_new: no EOS before this many new notes.
    Past block_size notes the cache is rebuilt from the last block_size - slide notes (default slide block_size // 4).
    """
    cfg = model.config
    L = cfg.block_size
    slide = slide or L // 4
    device = streams[0].device
    B, n0 = streams[0].shape
    total = n0 + max_new
    out = [torch.zeros(B, total, dtype=torch.long, device=device) for _ in range(4)]
    for o, s in zip(out, streams):
        o[:, :n0] = s
    n_prog = cfg.n_programs
    prog_out = torch.zeros(B, total, dtype=torch.long, device=device) if n_prog else None
    if n_prog and programs is not None:
        prog_out[:, :n0] = programs
        out[2][:, :n0] = torch.where(programs == DRUM_PROGRAM, 0, out[2][:, :n0])  # drums: duration 0, as trained
    fixed = torch.full((B, 1), int(program), dtype=torch.long, device=device) if n_prog and program is not None \
        else None
    prog_mask = None
    if n_prog and program is None and allowed_programs is not None:
        prog_mask = torch.full((n_prog,), -float('inf'), device=device)
        prog_mask[torch.as_tensor(list(allowed_programs), device=device)] = 0.0
    specials = cfg.pitch_size > BOS_PITCH
    new_i = torch.zeros((), dtype=torch.long, device=device)  # notes generated so far (for min_new)
    note_program = [None]

    def sample(logits, name):
        if name == 'program' and fixed is not None:
            note_program[0] = fixed
            return fixed
        logits = logits[:, -1, :].float()
        if name == 'program' and prog_mask is not None:
            logits = logits + prog_mask
        logits = logits / (program_temperature if name == 'program' and program_temperature else temperature)
        if name == 'pitch' and specials:
            logits[:, BOS_PITCH] = -float('inf')
            if min_new:
                logits[:, EOS_PITCH] = torch.where(new_i < min_new, -float('inf'), logits[:, EOS_PITCH])
        if top_k:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits = logits.masked_fill(logits < v[:, [-1]], -float('inf'))
        if min_p:
            probs = F.softmax(logits, dim=-1)
            logits = logits.masked_fill(probs < min_p * probs.max(dim=-1, keepdim=True).values, -float('inf'))
        probs = F.softmax(logits, dim=-1)
        if top_p:
            sorted_p, order = torch.sort(probs, dim=-1, descending=True)
            drop = sorted_p.cumsum(-1) - sorted_p > top_p
            probs = probs.scatter(-1, order, sorted_p.masked_fill(drop, 0.0))
        nxt = torch.multinomial(probs, num_samples=1)
        if name == 'program':
            note_program[0] = nxt
        elif name == 'duration' and note_program[0] is not None:
            nxt = torch.where(note_program[0] == DRUM_PROGRAM, 0, nxt)  # drum durations are never trained
        return nxt

    dtype = next(model.parameters()).dtype
    if device.type == 'cuda' and torch.is_autocast_enabled():
        dtype = torch.get_autocast_gpu_dtype()
    cache = KVCache(cfg.n_layer, B, cfg.n_head, min(L, total), cfg.n_embd // cfg.n_head, device, dtype)

    def prefill(n):
        """Rebuild the cache from the window ending at note n: (last hidden state, cache fill)."""
        a = 0 if n <= L else n - (L - slide)
        window = [o[:, a:n] for o in out]
        if n - a == 1:
            cache.pos.fill_(0)  # a 1-note window takes the one-step path at slot 0
        prog = prog_out[:, a:n] if prog_out is not None else None
        return model.encode(*window, program=prog, cond=cond, cache=cache)[:, [-1], :], n - a

    step_in = [torch.zeros(B, 1, dtype=torch.long, device=device) for _ in range(4)]
    step_prog = torch.zeros(B, 1, dtype=torch.long, device=device) if n_prog else None
    graph = None
    if cuda_graph and device.type == 'cuda':
        stream = _SIDE_STREAMS.setdefault(str(device), torch.cuda.Stream(device))
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                model.encode(*step_in, program=step_prog, cond=cond, cache=cache)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step_out = model.encode(*step_in, program=step_prog, cond=cond, cache=cache)

    def step(new, pos, prog):
        for buf, t in zip(step_in, new):
            buf.copy_(t)
        if step_prog is not None:
            step_prog.copy_(prog)
        cache.pos.fill_(pos)
        if graph is not None:
            graph.replay()
            return step_out
        return model.encode(*step_in, program=step_prog, cond=cond, cache=cache)

    h, filled = prefill(n0)
    for i in range(max_new):
        nxt = model.cascade.sample(h, sample)
        new = [nxt[name] for name in STREAM_ORDER]
        n = n0 + i
        for o, t in zip(out, new):
            o[:, n:n + 1] = t
        if prog_out is not None:
            prog_out[:, n:n + 1] = nxt['program']
        new_i.add_(1)
        if i == max_new - 1:
            break
        if filled < L:
            h = step(new, filled, prog_out[:, n:n + 1] if prog_out is not None else None)
            filled += 1
        else:
            h, filled = prefill(n + 1)
    return tuple(out) + (prog_out if prog_out is not None else torch.zeros_like(out[0]),)


def piece_end(pitch_row, start=1):
    """Index of the row's first EOS at or after `start` (len if none): the notes of a piece are [start, end)."""
    eos = (pitch_row[start:] == EOS_PITCH).nonzero()
    return start + int(eos[0]) if len(eos) else len(pitch_row)


def row_to_midi(result, r, start, max_delta=None):
    """Row r of generate()'s result from note `start` to its EOS -> PrettyMIDI."""
    from musicar_train.tokenizer import tokens_to_midi
    end = piece_end(result[0][r], start)
    cols = [t[r, start:end].cpu().numpy() for t in result]
    return tokens_to_midi(*cols[:4], programs=cols[4], max_delta=max_delta)


def parse_programs(text):
    """'0,33,128' -> [0, 33, 128] (GM programs, 128 = drums)."""
    programs = [int(p) for p in str(text).split(',') if p.strip()]
    if not programs or not all(0 <= p < N_PROGRAMS for p in programs):
        raise ValueError(f'{text!r}: GM programs 0-127, 128 = drums')
    return programs
