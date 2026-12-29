"""Shared-factor Tucker operations on tensors X of shape (d1, d2, d3, H).

The last mode indexes attention heads and is never factorised, so every head
keeps its own core slice:  X ~= G x1 U1 x2 U2 x3 U3,  G of shape (R1, R2, R3, H).
"""

import math

import torch


def reconstruct(G, U1, U2, U3):
    """G x1 U1 x2 U2 x3 U3."""
    Y = torch.einsum('abch,ia->ibch', G, U1)
    Y = torch.einsum('ibch,jb->ijch', Y, U2)
    return torch.einsum('ijch,kc->ijkh', Y, U3)


def project_core(X, U1, U2, U3):
    """X x1 U1^T x2 U2^T x3 U3^T."""
    Y = torch.einsum('ijkh,ia->ajkh', X, U1)
    Y = torch.einsum('ajkh,jb->abkh', Y, U2)
    return torch.einsum('abkh,kc->abch', Y, U3)


# --------------------------------------------------------- linear algebra

def robust_svd(M):
    """Thin SVD; falls back to the gesvd driver, then to LAPACK on the CPU."""
    try:
        return torch.linalg.svd(M, full_matrices=False)
    except Exception:
        pass
    if M.is_cuda:
        try:
            return torch.linalg.svd(M, full_matrices=False, driver='gesvd')
        except Exception:
            pass
    P, s, Qt = torch.linalg.svd(M.double().cpu(), full_matrices=False)
    return P.to(M.device, M.dtype), s.to(M.device, M.dtype), Qt.to(M.device, M.dtype)


def top_eigvecs(M, r):
    """Leading r eigenvectors of a symmetric matrix, largest eigenvalue first."""
    try:
        _, vecs = torch.linalg.eigh(M)
    except Exception:
        M = M.double()
        M = M + 1e-8 * M.diagonal().mean() * torch.eye(M.shape[0], device=M.device, dtype=M.dtype)
        vecs = torch.linalg.eigh(M)[1].float()
    return vecs[:, -r:].flip(-1).contiguous()


def polar(M, eps=1e-8):
    """Orthogonal polar factor of M (d x r, d >= r): argmax_{U^T U = I} tr(U^T M)."""
    if not torch.isfinite(M).all():
        M = torch.nan_to_num(M, nan=0.0, posinf=0.0, neginf=0.0)
    d, r = M.shape
    if r >= 1024:
        if d != r:                      # Newton-Schulz: matrix products only
            U = M / M.norm()
            for _ in range(20):
                U = 1.5 * U - 0.5 * U @ (U.T @ U)
            I = torch.eye(r, device=U.device, dtype=U.dtype)
            if (U.T @ U - I).abs().max() < 2e-2:
                for _ in range(2):
                    U = 1.5 * U - 0.5 * U @ (U.T @ U)
                return U.contiguous()
        P, _, Qt = robust_svd(M)
        return (P @ Qt).contiguous()
    gram = M.T @ M
    try:
        evals, V = torch.linalg.eigh(gram)
    except Exception:
        try:
            evals, V = torch.linalg.eigh(gram.double())
            evals, V = evals.float(), V.float()
        except Exception:
            P, _, Qt = robust_svd(M.double())
            return (P @ Qt).float().contiguous()
    if evals[0] < eps * evals[-1]:      # rank-deficient
        P, _, Qt = robust_svd(M)
        return (P @ Qt).contiguous()
    U = M @ ((V * evals.clamp_min(eps * evals[-1]).rsqrt()) @ V.T)
    for _ in range(3):
        U = 1.5 * U - 0.5 * U @ (U.T @ U)
    return U.contiguous()


# ----------------------------------------------------------- decomposition

@torch.no_grad()
def hooi(X, R1, R2, R3, max_iter=50, tol=1e-2):
    """HOSVD initialisation followed by HOOI sweeps over modes 1-3."""
    norm_x = X.norm()
    U1 = top_eigvecs(torch.einsum('ijkh,ljkh->il', X, X), R1)
    U2 = top_eigvecs(torch.einsum('ijkh,ilkh->jl', X, X), R2)
    U3 = top_eigvecs(torch.einsum('ijkh,ijlh->kl', X, X), R3)
    prev = None
    for _ in range(max_iter):
        Y = torch.einsum('ijkh,jb->ibkh', X, U2)
        Y = torch.einsum('ibkh,kc->ibch', Y, U3)
        U1 = top_eigvecs(torch.einsum('ibch,lbch->il', Y, Y), R1)
        Y = torch.einsum('ijkh,ia->ajkh', X, U1)
        Y = torch.einsum('ajkh,kc->ajch', Y, U3)
        U2 = top_eigvecs(torch.einsum('ajch,alch->jl', Y, Y), R2)
        Y = torch.einsum('ijkh,ia->ajkh', X, U1)
        Y = torch.einsum('ajkh,jb->abkh', Y, U2)
        U3 = top_eigvecs(torch.einsum('abkh,ablh->kl', Y, Y), R3)
        G = project_core(X, U1, U2, U3)
        err = math.sqrt(max(0.0, 1.0 - (G.norm() / norm_x).item() ** 2))
        if err < tol or (prev is not None and abs(prev - err) < 1e-6):
            break
        prev = err
    return U1, U2, U3, G


def procrustes_update(X, G, Ua, Ub, mode):
    """Best orthonormal factor of one mode, given the core and the other two."""
    if mode == 1:                       # Ua = U2, Ub = U3
        C = torch.einsum('abch,jb->ajch', G, Ua)
        C = torch.einsum('ajch,kc->ajkh', C, Ub)
        M = torch.einsum('ijkh,ajkh->ia', X, C)
    elif mode == 2:                     # Ua = U1, Ub = U3
        C = torch.einsum('abch,ia->ibch', G, Ua)
        C = torch.einsum('ibch,kc->ibkh', C, Ub)
        M = torch.einsum('ijkh,ibkh->jb', X, C)
    else:                               # Ua = U1, Ub = U2
        C = torch.einsum('abch,ia->ibch', G, Ua)
        C = torch.einsum('ibch,jb->ijch', C, Ub)
        M = torch.einsum('ijkh,ijch->kc', X, C)
    return polar(M)


def refit(X, U1, U2, U3, G, mask, update_u1=True):
    """One Procrustes sweep over the factors, then the core on its support."""
    if update_u1:
        U1 = procrustes_update(X, G, U2, U3, mode=1)
    U2 = procrustes_update(X, G, U1, U3, mode=2)
    U3 = procrustes_update(X, G, U1, U2, mode=3)
    return U1, U2, U3, project_core(X, U1, U2, U3) * mask


@torch.no_grad()
def prune_core(X, U1, U2, U3, G, nnz, alpha, refits=1, u1_every=1):
    """Gradual magnitude pruning of the core to `nnz` entries.

    Each round removes the fraction `alpha` of the surviving entries, then
    refits the factors and the core `refits` times (0 disables refitting).
    U1 is updated in every `u1_every`-th round.
    """
    G = G.contiguous()
    nnz, kept = int(nnz), G.numel()
    if nnz >= kept:
        return U1, U2, U3, G
    alive = torch.ones(kept, dtype=torch.bool, device=G.device)
    mask = alive.view(G.shape)
    rnd = 0
    while kept > nnz:
        drop = min(math.ceil(alpha * kept), kept - nnz)
        score = G.abs().masked_fill(~mask, float('inf')).reshape(-1)
        alive[torch.argsort(score)[:drop]] = False
        kept -= drop
        G = G * mask
        if refits:
            last = U1, U2, U3, G
            for _ in range(refits):
                U1, U2, U3, G = refit(X, U1, U2, U3, G, mask, rnd % u1_every == 0)
            if not torch.isfinite(G).all():
                U1, U2, U3, G = last
                refits = 0
                print('  refitting stopped: non-finite core', flush=True)
        rnd += 1
    return U1, U2, U3, G


# ---------------------------------------------------------------- 2:4 core

def mask_n_of_4(G, keep):
    """Mask of the `keep` largest entries in every group of 4 core rows."""
    g = G.reshape(G.shape[0] // 4, 4, -1)
    order = g.abs().argsort(dim=1)
    mask = torch.ones_like(g, dtype=torch.bool)
    mask.scatter_(1, order[:, :4 - keep, :], False)
    return mask.reshape(G.shape)


@torch.no_grad()
def prune_core_24(X, U1, U2, U3, G, final_refits=6):
    """Anneal the core 4 -> 3 -> 2 entries per group, then refit on the support."""
    G = G.contiguous()
    for keep in (3, 2):
        mask = mask_n_of_4(G, keep)
        G = G * mask
        new = refit(X, U1, U2, U3, G, mask)
        if torch.isfinite(new[3]).all():
            U1, U2, U3, G = new
    for i in range(final_refits):
        new = refit(X, U1, U2, U3, G, mask, i % 2 == 0)
        if not torch.isfinite(new[3]).all():
            break
        U1, U2, U3, G = new
    return U1, U2, U3, G


def interleave_rows(U1, G):
    """Permute core rows so each group of 4 has one row per energy quartile.

    HOOI orders rows by energy; without this, 2:4 would group the strongest
    rows together and drop half of them.
    """
    q = G.shape[0] // 4
    perm = torch.tensor([i + j * q for i in range(q) for j in range(4)], device=G.device)
    return U1[:, perm].contiguous(), G[perm].contiguous()


# ----------------------------------------------- sparsity-aligned rotation

def rotate_core(U1, U2, G, project, iters=15, min_gain=0.005, tol=1e-4):
    """Rotate the bases so that more core energy survives `project`.

    `project` maps a core to its sparse version. The rotation (Q1, Q2) leaves
    the dense reconstruction unchanged; it is kept only if the surviving share
    of the core norm rises by more than `min_gain`.
    """
    R1, R2 = G.shape[:2]

    def rotated(Q1, Q2):
        return torch.einsum('jb,ajkh->abkh', Q2, torch.einsum('ia,ijkh->ajkh', Q1, G))

    Q1 = torch.eye(R1, device=G.device, dtype=G.dtype)
    Q2 = torch.eye(R2, device=G.device, dtype=G.dtype)
    before = (project(G).norm() / G.norm()).item()
    after = -1.0
    for _ in range(iters):
        Gr = rotated(Q1, Q2)
        P = project(Gr)
        share = (P.norm() / Gr.norm()).item()
        if share != share or share - after < tol:       # NaN or converged
            break
        after = share
        T = torch.einsum('jb,ijkh->ibkh', Q2, G)
        Q1 = polar(T.reshape(R1, -1) @ P.reshape(R1, -1).T)
        T = torch.einsum('ia,ijkh->ajkh', Q1, G)
        Q2 = polar(T.permute(1, 0, 2, 3).reshape(R2, -1) @ P.permute(1, 0, 2, 3).reshape(R2, -1).T)
    if torch.isfinite(Q1).all() and torch.isfinite(Q2).all() and after - before > min_gain:
        return U1 @ Q1, U2 @ Q2, rotated(Q1, Q2), True
    return U1, U2, G, False


def topk_projection(K):
    def project(G):
        thr = torch.topk(G.abs().reshape(-1), K, sorted=False).values.min()
        return G * (G.abs() >= thr)
    return project
