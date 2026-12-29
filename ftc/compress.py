"""FTC and the methods that share its pipeline (enh-LeSTD, TLLM-gen, Seq-SVD).

Q, K and V of one layer form a tensor X of shape (d, dh, 1, H) with one slot per
query, key and value head (H = h + 2 kv). Layers are compressed in order. Two
activation streams run along: the dense model's (T) and the partially
compressed model's (S); each layer is fitted to the statistics of S.
"""

import math
import time

import torch

from .metric import gram, output_target_map, whitening
from .models import block_output
from .tucker import (hooi, interleave_rows, mask_n_of_4, project_core, prune_core, prune_core_24,
                     reconstruct, robust_svd, rotate_core, top_eigvecs, topk_projection)

MAX_GROWTH = 10.0       # reject a fit whose norm exceeds this multiple of the original


# ------------------------------------------------------------ Q/K/V tensor

def stack_heads(arch, blk, repeat_kv=False):
    """Head-concat tensor. `repeat_kv` repeats each K/V head to match the Q heads."""
    rep = arch.h // arch.kv if repeat_kv else 1
    slots = []
    for lin, n in zip(arch.qkv(blk), (arch.h, arch.kv, arch.kv)):
        S = lin.weight.detach().T.reshape(arch.d, n, arch.dh).permute(0, 2, 1).float()
        slots.append(S.repeat_interleave(rep, dim=2) if n == arch.kv and rep > 1 else S)
    return torch.cat(slots, dim=2).unsqueeze(2)


def unstack_heads(arch, blk, X, repeat_kv=False):
    """Write X back into the projections, averaging repeated K/V heads."""
    rep = arch.h // arch.kv if repeat_kv else 1
    at = 0
    for lin, n in zip(arch.qkv(blk), (arch.h, arch.kv, arch.kv)):
        r = rep if n == arch.kv else 1
        S = X[:, :, 0, at:at + n * r]
        at += n * r
        if r > 1:
            S = S.reshape(arch.d, arch.dh, n, r).mean(-1)
        lin.weight.data.copy_(S.permute(0, 2, 1).reshape(arch.d, n * arch.dh).T.to(lin.weight.dtype))


# --------------------------------------------------------------- allocator

def rank_grid(d, dh):
    r1 = [r for r in (384, 512, 640, 768, 1024, 1280, 1536, 2048, 2560, 3072, 3584, 4096) if r <= d]
    if d not in r1:
        r1.append(d)
    return [(a, b) for a in r1 for b in sorted({dh // 2, 3 * dh // 4, 7 * dh // 8, dh})]


@torch.no_grad()
def allocate(X, budget, beta, charge_index):
    """Choose (R1, R2, K) for a parameter budget from one full-rank HOSVD.

    Minimises  E_subspace + beta * E_pruned,  the energy outside the retained
    subspace plus the discounted energy of the core entries that are dropped.
    With `charge_index` the sparse index counts against the budget, priced as
    the cheaper of a bitmap and a coordinate list, in 16-bit values.
    """
    d, dh, _, H = X.shape
    G = project_core(X, top_eigvecs(torch.einsum('ijkh,ljkh->il', X, X), d),
                     top_eigvecs(torch.einsum('ijkh,ilkh->jl', X, X), dh),
                     top_eigvecs(torch.einsum('ijkh,ijlh->kl', X, X), 1))
    energy = G * G
    total = energy.sum().item()
    best = None
    for R1, R2 in rank_grid(d, dh):
        left = budget - (d * R1 + dh * R2 + 1)
        if left <= 0:
            continue
        core = R1 * R2 * H
        K = int(left)
        if charge_index:
            bits = math.ceil(math.log2(core))
            K = max(int(left // (1 + bits / 16)), int(left - core / 16))
        if K <= 0:
            continue
        K = min(K, core)
        e = energy[:R1, :R2].reshape(-1)
        block = e.sum().item()
        kept = block if K == core else torch.sort(e, descending=True).values[:K].sum().item()
        cost = (total - block) + beta * (block - kept)
        if best is None or cost < best[0]:
            best = cost, R1, R2, K
    if best is None:
        raise ValueError('no rank candidate fits the budget')
    return best[1:]


# --------------------------------------------------------- Q/K/V compression

def fit_core(X, budget, cfg):
    """Fit a Tucker model of X. Returns (U1, U2, U3, G, info)."""
    d, dh, _, H = X.shape
    if cfg.core == 'dense':
        R2 = cfg.r2 or dh
        R1 = cfg.r1 or int((budget - dh * R2) / (d + R2 * H)) // 4 * 4
        K = R1 * R2 * H
        fit = hooi(X, R1, R2, 1)
    elif cfg.core == '2:4':
        R2 = cfg.r2 or min(dh, 128)
        R1 = int((budget - dh * R2) / (d + 0.5 * R2 * H))
        R1 = max(4, min(d, R1 // 4 * 4))
        K = R1 * R2 * H // 2
        for rotate in (True, False):
            U1, U2, U3, G = hooi(X, R1, R2, 1)
            U1, G = interleave_rows(U1, G)
            if rotate:
                U1, U2, G, _ = rotate_core(U1, U2, G, lambda A: A * mask_n_of_4(A, 2))
            fit = prune_core_24(X, U1, U2, U3, G)
            Xh = reconstruct(fit[3], *fit[:3])
            if torch.isfinite(Xh).all() and Xh.norm() <= 10 * X.norm():
                break
    else:
        if cfg.r1:
            R1, R2 = cfg.r1, cfg.r2 or dh
            K = int(budget) - (d * R1 + dh * R2)
        else:
            R1, R2, K = allocate(X, budget, cfg.beta, cfg.charge_index)
        U1, U2, U3, G = hooi(X, R1, R2, 1)
        if K < G.numel():
            U1, U2, G, _ = rotate_core(U1, U2, G, topk_projection(K))
        fit = prune_core(X, U1, U2, U3, G, K, cfg.alpha, cfg.refits, u1_every=2)
    params = K + d * R1 + dh * R2
    return *fit, {'R1': R1, 'R2': R2, 'K': K, 'density': K / (R1 * R2 * H), 'params': params}


def damping_schedule(cfg):
    """Whitening dampings to try in turn; None stands for the identity metric."""
    out = [cfg.damping]
    while out[-1] < 5:
        out.append(out[-1] * 10)
    return out + [None]


@torch.no_grad()
def compress_qkv(arch, blk, C_s, C_st, cfg, repeat_kv=False):
    """Compress Q, K and V jointly and write them back. Returns a record."""
    X = stack_heads(arch, blk, repeat_kv)
    if C_st is not None:
        X = torch.einsum('ab,bjkh->ajkh', output_target_map(C_s, C_st, cfg.mu), X)
    for damping in damping_schedule(cfg) if cfg.whiten else [None]:
        if damping is None:
            F = Fi = torch.eye(arch.d, device=X.device)
        else:
            F, Fi = whitening(C_s, damping)
        Xw = torch.einsum('ab,bjkh->ajkh', F, X)
        if cfg.slice_norm:
            scale = Xw.norm(dim=(0, 1), keepdim=True)
            scale = scale.clamp_min(scale.max() * 1e-3)
            Xw = Xw / scale
        U1, U2, U3, G, info = fit_core(Xw, cfg.ratio * arch.qkv_params, cfg)
        Xh = reconstruct(G, U1, U2, U3)
        if cfg.slice_norm:
            Xh = Xh * scale
        Xh = torch.einsum('ab,bjkh->ajkh', Fi, Xh)
        if torch.isfinite(Xh).all() and (Xh.norm() / X.norm()).item() <= MAX_GROWTH:
            break
        print(f'  Q/K/V fit rejected at damping {damping}', flush=True)
    else:
        print('  Q/K/V left dense', flush=True)
        return {'ratio': 1.0, 'dense': True}
    unstack_heads(arch, blk, Xh, repeat_kv)
    ratio = info.pop('params') / arch.qkv_params
    return {'ratio': ratio, 'error': ((Xh - X).norm() / X.norm()).item(),
            'damping': 'identity' if damping is None else damping, **info}


@torch.no_grad()
def compress_qkv_best_layout(arch, blk, C_s, C_st, cfg):
    """Fit head-concat and K/V repeat-expand; keep the lower whitened error."""
    projs = arch.qkv(blk)
    dense = [p.weight.detach().clone() for p in projs]
    F, _ = whitening(C_s, cfg.damping)
    best = None
    for repeat_kv in (False, True):
        for p, W in zip(projs, dense):
            p.weight.data.copy_(W)
        rec = compress_qkv(arch, blk, C_s, C_st, cfg, repeat_kv)
        num = den = 0.0
        for p, W in zip(projs, dense):
            num += (F @ (p.weight.detach().float() - W.float()).T).norm().item() ** 2
            den += (F @ W.float().T).norm().item() ** 2
        rec['layout'] = 'repeat-expand' if repeat_kv else 'head-concat'
        rec['whitened_error'] = (num / den) ** 0.5
        if best is None or rec['whitened_error'] < best[0]['whitened_error']:
            best = rec, [p.weight.detach().clone() for p in projs]
    for p, W in zip(projs, best[1]):
        p.weight.data.copy_(W)
    return best[0]


# ----------------------------------------------------- single-matrix fit

@torch.no_grad()
def compress_matrix(lin, C_s, C_st, cfg):
    """Whitened truncated SVD of one projection. Returns the stored fraction."""
    m, n = lin.weight.shape
    r = int(cfg.ratio * m * n / (m + n))
    W = lin.weight.detach().float().T.contiguous()
    if C_st is not None:
        W = output_target_map(C_s, C_st, cfg.mu) @ W
    for damping in damping_schedule(cfg):
        if damping is None:
            F = Fi = torch.eye(n, device=W.device)
        else:
            F, Fi = whitening(C_s, damping)
        U, s, Vt = robust_svd(F @ W)
        Wh = Fi @ ((U[:, :r] * s[:r]) @ Vt[:r])
        if torch.isfinite(Wh).all() and (Wh.norm() / W.norm()).item() <= MAX_GROWTH:
            lin.weight.data.copy_(Wh.T.to(lin.weight.dtype))
            return r * (m + n) / (m * n)
    print('  matrix left dense', flush=True)
    return 1.0


# ---------------------------------------------------------------- pipeline

class StopForward(Exception):
    pass


@torch.no_grad()
def capture_inputs(model, arch, windows, offload=False):
    """Inputs of the first decoder layer and the keyword arguments it receives."""
    dtype = next(model.parameters()).dtype
    X = torch.zeros(len(windows), windows[0].shape[1], arch.d, dtype=dtype)
    kwargs, first = {}, arch.layers[0]

    class Catcher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.i = 0
            if hasattr(first, 'attention_type'):        # read by the model loop
                self.attention_type = first.attention_type

        def forward(self, hidden_states, **kw):
            X[self.i] = hidden_states[0].cpu()
            self.i += 1
            kwargs.update(kw)
            raise StopForward

    if offload:
        for m in arch.embed:
            m.cuda()
    arch.layers[0] = Catcher()
    try:
        for w in windows:
            try:
                model(w.cuda())
            except StopForward:
                pass
    finally:
        arch.layers[0] = first
    if offload:
        for m in arch.embed:
            m.cpu()
        torch.cuda.empty_cache()
    for k in ('layer_past', 'past_key_value', 'past_key_values'):
        kwargs.pop(k, None)
    return X, {**kwargs, 'use_cache': False}


@torch.no_grad()
def run_block(blk, X, kwargs, record=None):
    """Outputs of `blk` on the stream X; with `record`, also that module's inputs."""
    out, seen = torch.empty_like(X), []
    hook = record and record.register_forward_pre_hook(lambda m, a: seen.append(a[0][0].cpu()))
    for j in range(X.shape[0]):
        out[j] = block_output(blk(X[j:j + 1].cuda(), **kwargs))[0].cpu()
    if hook:
        hook.remove()
        return out, torch.stack(seen)
    return out


def mix(C, C_dense, a):
    return (1 - a) * C + a * C_dense if a > 0 else C


@torch.no_grad()
def compress_model(model, arch, windows, cfg):
    """Compress every layer in place. Returns one record per layer."""
    t0 = time.time()
    T, kwargs = capture_inputs(model, arch, windows, cfg.offload)
    S = T.clone()
    a = 1.0 if cfg.no_sequential else cfg.anchor
    records = []
    for i, blk in enumerate(arch.layers):
        if cfg.offload:
            blk.cuda()
        norm, o = arch.norm(blk), arch.o(blk)
        x_s, x_t = (torch.stack([norm(Z[j:j + 1].cuda()).to(Z.dtype)[0].cpu()
                                 for j in range(len(Z))]) for Z in (S, T))
        C_s, C_st = gram(x_s, x_s), None
        if cfg.qkv_target:
            C_st = gram(x_s, x_t)
        if i > 0 and (cfg.qkv_target or cfg.no_sequential) and a > 0:
            C_t = gram(x_t, x_t)
            C_s = mix(C_s, C_t, a)
            C_st = mix(C_st, C_t, a) if cfg.qkv_target else None
        T_next, y_t = run_block(blk, T, kwargs, record=o)

        if cfg.no_joint:
            ratios = [compress_matrix(p, C_s, C_st, cfg) for p in arch.qkv(blk)]
            rec = {'ratio': sum(ratios) / 3, 'dense': 1.0 in ratios}
        elif cfg.layout == 'auto':
            rec = compress_qkv_best_layout(arch, blk, C_s, C_st, cfg)
        else:
            rec = compress_qkv(arch, blk, C_s, C_st, cfg, cfg.layout == 'repeat-expand')

        # W_O: metric and target from the attention output after compressed Q/K/V
        _, y_s = run_block(blk, S, kwargs, record=o)
        C_o, C_ot = gram(y_s, y_s), gram(y_s, y_t)
        if a > 0:
            C_t = gram(y_t, y_t)
            C_o, C_ot = mix(C_o, C_t, a), mix(C_ot, C_t, a)
        rec['ratio_o'] = compress_matrix(o, C_o, C_ot if cfg.o_target else None, cfg)

        S, T = torch.nan_to_num(run_block(blk, S, kwargs)), T_next
        if cfg.offload:
            blk.cpu()
        torch.cuda.empty_cache()
        records.append({'layer': i, **rec})
        print(f'layer {i}: ' + ' '.join(f'{k}={v:.4g}' if isinstance(v, float) else f'{k}={v}'
                                        for k, v in rec.items()) + f' ({time.time() - t0:.0f}s)',
              flush=True)
    return records
