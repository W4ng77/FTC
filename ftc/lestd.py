"""LeSTD in its original form, for multi-head attention models.

Each layer is a tensor (d, dh, 4, h) holding Q, K, V and W_O^T per head. It is
fitted in weight space, without calibration data.
"""

import time

import torch

from .tucker import hooi, prune_core, reconstruct


def stack(arch, blk):
    def split(W):
        return W.reshape(arch.d, arch.h, arch.dh).permute(0, 2, 1).float()
    return torch.stack([split(p.weight.detach().T) for p in arch.qkv(blk)]
                       + [split(arch.o(blk).weight.detach())], dim=2)


def unstack(arch, blk, X):
    W = [X[:, :, j].permute(0, 2, 1).reshape(arch.d, arch.h * arch.dh) for j in range(4)]
    for lin, w in zip(arch.qkv(blk), W):
        lin.weight.data.copy_(w.T)
    arch.o(blk).weight.data.copy_(W[3])


@torch.no_grad()
def compress_model(arch, ratio, R1, R2, R3=4, alpha=0.02, refits=2):
    if arch.kv != arch.h:
        raise ValueError('native LeSTD needs multi-head attention; use --method enh-lestd')
    t0 = time.time()
    total = 4 * arch.d * arch.d
    nnz = int(round(ratio * total)) - (arch.d * R1 + arch.dh * R2 + 4 * R3)
    if not 0 < nnz <= R1 * R2 * R3 * arch.h:
        raise ValueError(f'ranks ({R1}, {R2}, {R3}) do not fit keep ratio {ratio}')
    records = []
    for i, blk in enumerate(arch.layers):
        X = stack(arch, blk).to('cuda')
        scale = X.norm(dim=(0, 1), keepdim=True)
        X = X / scale
        U1, U2, U3, G = prune_core(X, *hooi(X, R1, R2, R3), nnz, alpha, refits)
        Xh = reconstruct(G, U1, U2, U3)
        err = (Xh - X).norm().item() / X.norm().item()
        unstack(arch, blk, Xh * scale)
        torch.cuda.empty_cache()
        records.append({'layer': i, 'ratio': ratio, 'ratio_o': ratio, 'error': err,
                        'R1': R1, 'R2': R2, 'R3': R3, 'K': nnz})
        print(f'layer {i}: error={err:.4f} ({time.time() - t0:.0f}s)', flush=True)
    return records
