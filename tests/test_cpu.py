"""Runs every method on a tiny random model, without a GPU or downloads.

    CUDA_VISIBLE_DEVICES="" python -m pytest -q tests
"""

import os
import sys

import pytest
import torch
import transformers
from torch.overrides import TorchFunctionMode

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import compress as cli                                              # noqa: E402
from ftc import compress, data, models, tucker                      # noqa: E402


class OnCPU(TorchFunctionMode):
    """Send every 'cuda' request to the CPU."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        if getattr(func, '__name__', '') == 'cuda':
            return args[0]
        if str(kwargs.get('device', '')).startswith('cuda'):
            kwargs['device'] = 'cpu'
        return func(*('cpu' if isinstance(a, str) and a == 'cuda' else a for a in args), **kwargs)


def tokens(seed, n, length):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, 256, (1, length), generator=g) for _ in range(n)]


def tiny(kv):
    torch.manual_seed(0)
    return transformers.LlamaForCausalLM(transformers.LlamaConfig(
        hidden_size=128, num_attention_heads=8, num_key_value_heads=kv, num_hidden_layers=2,
        intermediate_size=128, vocab_size=256)).eval()


@pytest.fixture
def run(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.nn.Module, 'cuda', lambda self, *a: self)
    monkeypatch.setattr(data, 'calibration_windows', lambda tok, n, seed=42, corpus='': tokens(seed, 8, 64))
    monkeypatch.setattr(data, 'test_tokens', lambda tok, name: torch.cat(tokens(7, 2, 64), 1))
    ppl = data.perplexity
    monkeypatch.setattr(data, 'perplexity', lambda m, x, max_windows=None: ppl(m, x, seqlen=64))
    monkeypatch.setattr(compress, 'rank_grid', lambda d, dh: [(a, b) for a in (32, 64, 128) for b in (8, 16)])

    def go(argv, kv=2):
        model = tiny(kv)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        monkeypatch.setattr(models, 'load_model', lambda *a, **k: (model, None))
        with OnCPU():
            out = cli.main(argv.split() + ['--model', 'llama3', '--out', str(tmp_path)])
        changed = {k.split('.')[-2] for k, v in model.state_dict().items() if not torch.equal(v, before[k])}
        return out, changed
    return go


@pytest.mark.parametrize('argv', [
    '--method ftc', '--method ftc --layout head-concat', '--method ftc --core 2:4',
    '--method ftc --no-sequential', '--method ftc --qkv-target', '--method ftc --no-whiten',
    '--method seq-svd', '--method enh-lestd', '--method tllm-gen', '--method svd-llm',
    '--method basis', '--method mpifa'])
def test_method(run, argv):
    out, changed = run(argv + ' --ratio 0.6')
    assert changed == {'q_proj', 'k_proj', 'v_proj', 'o_proj'}
    assert out['ppl_wikitext2'] > 0
    assert out.get('ratio_values', 0) <= 0.6 + 1e-9


def test_native_lestd_needs_mha(run):
    out, _ = run('--method lestd --ratio 0.6 --r1 64 --r2 16', kv=8)
    assert out['layers'][0]['K'] > 0
    with pytest.raises(ValueError):
        run('--method lestd --ratio 0.6 --r1 64 --r2 16', kv=2)


def test_index_is_charged(run):
    d, dh, H = 128, 16, 12
    out, _ = run('--method ftc --ratio 0.6 --layout head-concat')
    for r in out['layers']:
        core = r['R1'] * r['R2'] * H
        index = min(core / 16, r['K'] * len(bin(core - 1)[2:]) / 16) if r['K'] < core else 0
        assert r['K'] + index + d * r['R1'] + dh * r['R2'] <= 0.6 * d * dh * H + 1


@pytest.mark.parametrize('repeat_kv', [False, True])
def test_head_layout_round_trip(repeat_kv):
    model = tiny(2)
    arch, blk = models.Arch(model), model.model.layers[0]
    before = [p.weight.clone() for p in arch.qkv(blk)]
    compress.unstack_heads(arch, blk, compress.stack_heads(arch, blk, repeat_kv), repeat_kv)
    for p, W in zip(arch.qkv(blk), before):
        assert torch.allclose(p.weight, W, atol=1e-6)


def test_24_pattern():
    X = torch.randn(32, 8, 1, 6)
    *_, G = tucker.prune_core_24(X, *tucker.hooi(X, 16, 8, 1))
    assert ((G.reshape(4, 4, -1) != 0).sum(1) <= 2).all()


def test_weight_file_round_trip(tmp_path):
    a, b = tiny(2), tiny(2)
    with torch.no_grad():
        a.model.layers[1].self_attn.o_proj.weight.mul_(2)
    models.save_weights(models.Arch(a), tmp_path / 'w.pt')
    models.load_weights(models.Arch(b), tmp_path / 'w.pt')
    assert torch.equal(a.model.layers[1].self_attn.o_proj.weight, b.model.layers[1].self_attn.o_proj.weight)
