"""SVD-LLM, Basis Sharing and MPIFA for MHA and GQA models.

All three whiten with input Grams of the dense model, estimated once per model.
"""

import math
import time

import torch

from .compress import capture_inputs, run_block
from .models import PROJ
from .tucker import robust_svd


@torch.no_grad()
def collect_grams(model, arch, windows, offload=False):
    """Input Grams of Q/K/V and W_O of every layer, from the dense model."""
    X, kwargs = capture_inputs(model, arch, windows, offload)
    grams = {}
    for i, blk in enumerate(arch.layers):
        if offload:
            blk.cuda()
        acc = {}

        def hook(key):
            def add(m, inp):
                x = inp[0].float().reshape(-1, inp[0].shape[-1])
                acc[key] = acc[key] + x.T @ x if key in acc else x.T @ x
            return add
        hooks = [arch.qkv(blk)[0].register_forward_pre_hook(hook('qkv')),
                 arch.o(blk).register_forward_pre_hook(hook('o'))]
        X = run_block(blk, X, kwargs)
        for h in hooks:
            h.remove()
        grams.update({f'{i}.{k}': v.double().cpu() for k, v in acc.items()})
        if offload:
            blk.cpu()
        torch.cuda.empty_cache()
    return grams


def cholesky_pair(C):
    """(L, L^-1) of a Gram, shifted by its smallest eigenvalue if indefinite."""
    C = C.cuda()
    try:
        L = torch.linalg.cholesky(C)
    except Exception:
        shift = 1e-6 - torch.linalg.eigvalsh(C)[0]
        L = torch.linalg.cholesky(C + shift * torch.eye(len(C), device=C.device, dtype=C.dtype))
    return L.float(), torch.linalg.inv(L).float()


def whitened_svd(W, L, Li, ratio):
    m, n = W.shape
    r = int(ratio * m * n / (m + n))
    U, s, Vt = robust_svd(W @ L)
    return (U[:, :r] * s[:r]) @ (Vt[:r] @ Li)


@torch.no_grad()
def svd_llm(arch, grams, ratio):
    """Per-matrix whitened truncated SVD."""
    for i, blk in enumerate(arch.layers):
        for key, lins in (('qkv', arch.qkv(blk)), ('o', [arch.o(blk)])):
            L, Li = cholesky_pair(grams[f'{i}.{key}'])
            for lin in lins:
                lin.weight.data.copy_(whitened_svd(lin.weight.data.float().cuda(), L, Li, ratio))


@torch.no_grad()
def basis_sharing(arch, grams, ratio, group=2):
    """Q, K and V each share a right basis across `group` layers; W_O is separate."""
    n = len(arch.layers)
    for g in range(0, n, group):
        ids = range(g, min(g + group, n))
        L, Li = cholesky_pair(sum(grams[f'{i}.qkv'] for i in ids))
        for p in range(3):
            lins = [arch.qkv(arch.layers[i])[p] for i in ids]
            W = torch.cat([lin.weight.data.float().cuda() @ L for lin in lins])
            r = int(ratio * W.shape[0] * arch.d / (arch.d + W.shape[0]))
            U, s, Vt = robust_svd(W)
            B = Vt[:r] @ Li
            for lin, Uk in zip(lins, U.split([lin.weight.shape[0] for lin in lins])):
                lin.weight.data.copy_((Uk[:, :r] * s[:r]) @ B)
        for i in ids:
            o = arch.o(arch.layers[i])
            o.weight.data.copy_(whitened_svd(o.weight.data.float().cuda(),
                                             *cholesky_pair(grams[f'{i}.o']), ratio))


class LowRankUpdate:
    """MPIFA update of one projection: whitened SVD start, then least squares.

    The regression target mixes the current output with a fraction `keep_old` of
    the dense model's output.
    """

    def __init__(self, lin, L, Li, ratio, keep_old):
        self.bias = lin.bias.detach().float() if lin.bias is not None else 0.0
        self.keep_old = keep_old
        self.W = W = lin.weight.data.float()
        m, n = W.shape
        r = min(m, n, int((m + n + 1 - math.sqrt((m + n + 1) ** 2 - 4 * m * n * ratio)) / 2))
        U, s, Vt = torch.linalg.svd(W @ L, full_matrices=False)
        root = torch.sqrt(s[:r])
        self.U, self.V = U[:, :r] * root, root[:, None] * (Vt[:r] @ Li)
        self.old, self.i, self.active = [], 0, False
        self.XX = torch.zeros(n, n, device=W.device)
        self.YX = torch.zeros_like(W)

    def record_dense(self, module, inputs, out):
        self.old.append((out.reshape(-1, out.shape[-1]).float() - self.bias).cpu())

    def accumulate(self, module, inputs, out):
        """Collect statistics; replace the output by the low-rank one."""
        if not self.active:
            return None
        x = inputs[0].float()
        flat = x.reshape(-1, x.shape[-1])
        y = out.reshape(-1, out.shape[-1]).float() - self.bias
        y = (1 - self.keep_old) * y + self.keep_old * self.old[self.i].to(x.device)
        self.i += 1
        self.XX += flat.T @ flat
        self.YX += y.T @ flat
        return (x @ self.V.T @ self.U.T + self.bias).to(out.dtype)

    def solve(self, ridge=1e-3):
        XX, YX = torch.nan_to_num(self.XX), torch.nan_to_num(self.YX)
        A = self.V @ XX @ self.V.T
        A = A + 1e-6 * A.diagonal().mean().clamp_min(1e-12) * torch.eye(len(A), device=A.device)
        self.U = torch.linalg.solve(A, YX @ self.V.T, left=False)
        lam = ridge * XX.diagonal().mean().clamp_min(1e-12)
        W = torch.linalg.solve(XX + lam * torch.eye(len(XX), device=XX.device),
                               YX + lam * self.W, left=False)
        self.V = torch.linalg.lstsq(self.U, W).solution
        return self.U @ self.V


@torch.no_grad()
def mpifa(model, arch, grams, windows, ratio, keep_old=0.25, offload=False):
    """Layer-wise reconstruction: Q/K/V first, then W_O on their new output."""
    t0 = time.time()
    X, kwargs = capture_inputs(model, arch, windows, offload)
    X_dense = X.clone()
    for i, blk in enumerate(arch.layers):
        if offload:
            blk.cuda()
        lins = dict(zip(PROJ + ('o',), arch.qkv(blk) + [arch.o(blk)]))
        whiten = {k: cholesky_pair(grams[f'{i}.{k}']) for k in ('qkv', 'o')}
        upd = {n: LowRankUpdate(lin, *whiten['o' if n == 'o' else 'qkv'], ratio, keep_old)
               for n, lin in lins.items()}
        hooks = [lins[n].register_forward_hook(u.record_dense) for n, u in upd.items()]
        X_dense = run_block(blk, X_dense, kwargs)
        for h in hooks:
            h.remove()
        hooks = [lins[n].register_forward_hook(u.accumulate) for n, u in upd.items()]
        for names in (PROJ, ('o',)):
            for n in names:
                upd[n].active = True
            run_block(blk, X, kwargs)
            for n in names:
                lins[n].weight.data.copy_(upd[n].solve().half())
                upd[n].active = False
        for h in hooks:
            h.remove()
        X = run_block(blk, X, kwargs)
        if offload:
            blk.cpu()
        del upd
        torch.cuda.empty_cache()
        print(f'mpifa layer {i} ({time.time() - t0:.0f}s)', flush=True)
