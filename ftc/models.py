"""Model loading, module access and compressed-weight files."""

import torch

MODELS = {
    'gptj': 'EleutherAI/gpt-j-6b',
    'llama2': 'NousResearch/Llama-2-13b-hf',
    'mistral': 'mistralai/Mistral-7B-v0.3',
    'llama3': 'NousResearch/Meta-Llama-3-8B',
    'qwen': 'Qwen/Qwen2.5-7B',
    'qwen3': 'Qwen/Qwen3-8B-Base',
    'qwen32': 'Qwen/Qwen3-32B',
}
PROJ = ('q_proj', 'k_proj', 'v_proj')


def load_model(name, offload=False, dtype=None):
    """Load a model on the GPU, or on the CPU when `offload` is set."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    kw = {'revision': 'float16'} if name == 'gptj' else {}
    dtype = dtype or (torch.float16 if name == 'gptj' else torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(MODELS[name], **kw)
    model = AutoModelForCausalLM.from_pretrained(MODELS[name], torch_dtype=dtype, **kw).eval()
    if not offload:
        model.cuda()
    return model, tok


def spread(model, arch):
    """Dispatch a CPU-resident model over the visible GPUs, spilling to the CPU."""
    from accelerate import dispatch_model, infer_auto_device_map
    n = torch.cuda.device_count()
    memory = {i: '34GiB' if n > 1 else '26GiB' for i in range(n)}
    memory['cpu'] = '200GiB'
    return dispatch_model(model, device_map=infer_auto_device_map(
        model, max_memory=memory, no_split_module_classes=[type(arch.layers[0]).__name__]))


def block_output(out):
    """Decoder layers return a tuple or a tensor, depending on transformers."""
    return out[0] if isinstance(out, tuple) else out


class Arch:
    """Uniform access to the attention modules and head geometry.

    d: model width, dh: head width, h / kv: number of query / key-value heads.
    """

    def __init__(self, model):
        cfg = model.config
        self.gptj = hasattr(model, 'transformer')
        if self.gptj:
            self.layers = model.transformer.h
            self.d, self.h = cfg.n_embd, cfg.n_head
            self.kv, self.dh = self.h, self.d // self.h
            self.embed = [model.transformer.wte]
        else:
            self.layers = model.model.layers
            self.d, self.h, self.kv = (cfg.hidden_size, cfg.num_attention_heads,
                                       cfg.num_key_value_heads)
            self.dh = getattr(cfg, 'head_dim', None) or self.d // self.h
            self.embed = [model.model.embed_tokens, model.model.rotary_emb]
        self.H = self.h + 2 * self.kv                   # head slots in Q | K | V
        self.qkv_params = self.d * self.dh * self.H
        self.o_params = self.o(self.layers[0]).weight.numel()

    def attn(self, blk):
        return blk.attn if self.gptj else blk.self_attn

    def norm(self, blk):
        return blk.ln_1 if self.gptj else blk.input_layernorm

    def qkv(self, blk):
        return [getattr(self.attn(blk), p) for p in PROJ]

    def o(self, blk):
        return self.attn(blk).out_proj if self.gptj else self.attn(blk).o_proj


def save_weights(arch, path):
    torch.save({f'{i}.{n}': lin.weight.data.cpu().clone()
                for i, blk in enumerate(arch.layers)
                for n, lin in zip(PROJ + ('o',), arch.qkv(blk) + [arch.o(blk)])}, path)
    print('saved', path, flush=True)


def load_weights(arch, path):
    for key, W in torch.load(path, map_location='cpu').items():
        i, n = key.split('.')
        blk = arch.layers[int(i)]
        lin = arch.o(blk) if n == 'o' else arch.qkv(blk)[PROJ.index(n)]
        lin.weight.data.copy_(W)
    print('loaded', path, flush=True)
