"""Activation statistics: Gram matrices, whitening and the dense-output target."""

import torch


def gram(a, b, chunk=8):
    """(1/N) a^T b for two CPU streams of shape (windows, tokens, d), in fp64."""
    d = a.shape[-1]
    out = torch.zeros(d, d, dtype=torch.float64, device='cuda')
    for i in range(0, a.shape[0], chunk):
        x = a[i:i + chunk].cuda().float().reshape(-1, d)
        y = x if b is a else b[i:i + chunk].cuda().float().reshape(-1, d)
        out += (x.T @ y).double()
    return out / (a.shape[0] * a.shape[1])


def whitening(C, damping=1e-4):
    """(F, F^-1) with F^T F = C + damping * mean(diag C) * I.

    If the Cholesky factorisation fails the damping is raised tenfold, up to
    1000x; the last resort is an eigenvalue square root.
    """
    C = torch.nan_to_num(C)
    C = 0.5 * (C + C.T)
    I = torch.eye(C.shape[0], device=C.device, dtype=C.dtype)
    for f in (damping, damping * 10, damping * 100, damping * 1000):
        try:
            L = torch.linalg.cholesky(C + f * C.diagonal().mean() * I)
            return L.T.float().contiguous(), torch.linalg.inv(L.T).float().contiguous()
        except Exception:
            continue
    try:
        ev, V = torch.linalg.eigh(C)
    except Exception:
        ev, V = (t.to(C.device) for t in torch.linalg.eigh(C.cpu()))
    ev = ev.clamp_min(damping * ev.max().clamp_min(1e-30))
    return ((ev.sqrt()[:, None] * V.T).float().contiguous(),
            (V * ev.rsqrt()).float().contiguous())


def output_target_map(C_s, C_st, mu):
    """A = (C_s + m I)^-1 (C_st + m I), with m = mu * mean(diag C_s).

    A W is the minimiser over W' of ||X_t W - X_s W'||^2 + m ||W' - W||^2: the
    weight that reproduces the dense model's output from the compressed
    model's input, pulled towards W.
    """
    C_s, C_st = torch.nan_to_num(C_s), torch.nan_to_num(C_st)
    d = C_s.diagonal().mean().clamp_min(1e-12)
    I = torch.eye(C_s.shape[0], device=C_s.device, dtype=C_s.dtype)
    for f in (1.0, 10.0, 100.0):
        m = mu * f * d
        try:
            return torch.linalg.solve(C_s + m * I, C_st + m * I).float()
        except Exception:
            continue
    return torch.linalg.lstsq(C_s + m * I, C_st + m * I).solution.float()
