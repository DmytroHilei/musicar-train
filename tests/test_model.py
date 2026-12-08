import torch

from musicar_train import checkpoint as ck
from musicar_train.config import Config, load_config
from musicar_train.data import window_conditions
from musicar_train.model import GPT, KVCache, ModelConfig
from musicar_train.sampling import generate, piece_end

TINY = dict(block_size=64, n_layer=2, n_head=2, n_embd=64)


def random_batch(cfg, B=3, T=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    sizes = [128, cfg.velocity_size, cfg.duration_size, cfg.delta_time_size]
    x = [torch.randint(0, n, (B, T + 1), generator=g) for n in sizes]
    prog = torch.randint(0, 129, (B, T + 1), generator=g) if cfg.n_programs else None
    streams = [t[:, :-1] for t in x]
    targets = [t[:, 1:] for t in x] + ([prog[:, 1:]] if prog is not None else [])
    return streams, prog[:, :-1] if prog is not None else None, targets


def test_loss_at_init_is_uniform():
    cfg = ModelConfig(**TINY, n_programs=129, cond_inst=True, n_density=16)
    model = GPT(cfg)
    streams, prog, targets = random_batch(cfg)
    parts, loss = model(*streams, program=prog, targets=targets)
    assert abs(parts['pitch'].item() - torch.log(torch.tensor(130.)).item()) < 0.3
    assert set(parts) == {'pitch', 'velocity', 'duration', 'delta_time', 'program'}


def test_kv_cache_matches_full_forward():
    torch.manual_seed(0)
    cfg = ModelConfig(**TINY, n_programs=129, cond_inst=True, n_density=16)
    model = GPT(cfg).eval()
    streams, prog, _ = random_batch(cfg, B=2, T=20)
    inst, dens = window_conditions(streams[0], streams[3], prog, 129, 16)
    cond = (inst, dens)
    full = model.encode(*streams, program=prog, cond=cond)
    cache = KVCache(cfg.n_layer, 2, cfg.n_head, cfg.block_size, cfg.n_embd // cfg.n_head, 'cpu', torch.float32)
    h = model.encode(*[s[:, :12] for s in streams], program=prog[:, :12], cond=cond, cache=cache)
    assert torch.allclose(h, full[:, :12], atol=1e-5)
    for t in range(12, 20):
        cache.pos.fill_(t)
        h = model.encode(*[s[:, t:t + 1] for s in streams], program=prog[:, t:t + 1], cond=cond, cache=cache)
        assert torch.allclose(h[:, 0], full[:, t], atol=1e-5)


def test_generate_shapes_and_rules():
    torch.manual_seed(0)
    cfg = ModelConfig(**TINY, n_programs=129, cond_inst=True, n_density=16)
    model = GPT(cfg).eval()
    streams = [torch.tensor([[128] * 2]).T.expand(2, 1).contiguous()] + [torch.zeros(2, 1, dtype=torch.long)] * 3
    out = generate(model, streams, 150, programs=torch.zeros(2, 1, dtype=torch.long), temperature=1.0, top_p=None,
                   allowed_programs=[0, 128], min_new=150)  # runs past block_size 64: cache rebuilds
    pitch, _, duration, _, program = out
    assert pitch.shape == (2, 151)
    assert (pitch[:, 1:] != 128).all()  # BOS is never sampled
    assert (pitch[:, 1:] != 129).all()  # no EOS before min_new
    assert set(program[:, 1:].unique().tolist()) <= {0, 128}
    assert (duration[:, 1:][program[:, 1:] == 128] == 0).all()  # drums: duration 0
    assert piece_end(pitch[0]) == 151


def test_export_and_load(tmp_path):
    cfg = ModelConfig(**TINY, n_programs=129, cond_inst=True, n_density=16)
    model = GPT(cfg)
    ck.save_atomic(dict(model_args=ck.model_args(cfg), iter_num=5, model=ck.bf16_state(model)),
                   tmp_path / 'run' / 'model_bf16.pt')
    ck.export_hub(tmp_path / 'run', tmp_path / 'hub')
    a, _ = ck.load_model(tmp_path / 'run')
    b, path = ck.load_model(tmp_path / 'hub')
    assert path.name == 'model.safetensors'
    streams, prog, targets = random_batch(cfg)
    assert torch.allclose(a(*streams, program=prog, targets=targets)[1], b(*streams, program=prog, targets=targets)[1])


def test_finetune_grows_piano_model_without_changing_it(tmp_path):
    torch.manual_seed(1)
    piano = ModelConfig(**TINY, pitch_size=128, n_programs=0, cond_inst=False, n_density=0)
    base = GPT(piano).eval()
    args = {k: getattr(piano, k) for k in ck.ARCH_KEYS}
    cfg = Config(instruments='multi', block_size=64)
    grown_cfg = ck.finetune_config(args, cfg)
    assert grown_cfg.n_programs == 129 and grown_cfg.pitch_size == 130
    grown = GPT(grown_cfg).eval()
    changed = ck.load_grown(grown, base.state_dict())
    assert any('program' in k for k in changed) and 'transformer.music_embeddings.pitch.weight' in changed
    g = torch.Generator().manual_seed(3)
    x = [torch.randint(0, n, (2, 33), generator=g) for n in (128, 32, 512, 512)]
    s, t = [v[:, :-1] for v in x], [v[:, 1:] for v in x]
    p0, _ = base(*s, targets=t)
    zeros = torch.zeros(2, 32, dtype=torch.long)
    p1, _ = grown(*s, program=zeros, targets=t + [zeros])
    for head in ('pitch', 'velocity', 'duration', 'delta_time'):
        if head == 'pitch':  # 2 new pitch rows (BOS / EOS) take a little probability mass
            assert abs(p0[head] - p1[head]) < 0.05
        else:
            assert torch.allclose(p0[head], p1[head], atol=1e-5), head


def test_refuses_text_checkpoints():
    import pytest
    with pytest.raises(SystemExit):
        ck.check_supported(dict(n_head=12, n_kv_head=12, text_dim=768), 'x')
    ck.check_supported(dict(n_head=12, n_kv_head=12, text_dim=0, heads='cascade'), 'x')


def test_config_parsing(tmp_path):
    f = tmp_path / 'c.toml'
    f.write_text('[run]\nrun_name = "a"\n[model]\nsize = "tiny"\nblock_size = 512\n')
    cfg = load_config([str(f), 'max_iters=7', 'learning_rate=3e-4', 'train_data=["x_train"]', 'compile=false'])
    assert (cfg.run_name, cfg.n_layer, cfg.block_size, cfg.max_iters) == ('a', 4, 512, 7)
    assert cfg.learning_rate == 3e-4 and cfg.compile is False and cfg.val_data == ['x_validation']
    import pytest
    with pytest.raises(ValueError, match='learning_rate'):
        load_config(['learnig_rate=1'])
    with pytest.raises(ValueError, match='integer'):
        load_config(['max_iters=abc'])
