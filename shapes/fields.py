"""Edits of a state, learned from pairs (a -> b). Each is a function h -> h'.

mean    one vector for every state (what a steering vector is; nano-steerlab's `find`)
affine  Wang, Xu, Hu 2026, "Affine Concept Fields" (arXiv 2612.33654), algorithm 1 at t = 1: whiten, rotate (Procrustes on the pairs), recolour, in the span of the leading displacements
ridge   least squares in the same span
free    affine that may also reflect: one step on a ring with an even number of values is no rotation (selective/maths.py)
shuffled  affine with the pairs mixed up: same clouds, no pairing. Has to be worse, or the pairing says nothing"""
import torch


def power(S, p):
    w, V = torch.linalg.eigh(S)
    return (V * w.clamp_min(w.max() * 1e-9) ** p) @ V.T


def fit(a, b, kind="affine", rank=8, ridge=1e-3, seed=0, span=None):
    """span [n, width]: edit inside these directions and nowhere else, instead of the leading displacements"""
    a, b = a.double(), b.double(); d = b - a; m = d.mean(0)
    if kind == "mean":
        return lambda h: h + m.to(h)
    if span is None:
        w, Q = torch.linalg.eigh(d @ d.T); r = min(rank, len(a) - 2, a.shape[1], int((w > w[-1] * 1e-9).sum())); U = torch.linalg.qr(d.T @ Q[:, -r:].flip(1))[0]
    else: U = torch.linalg.qr(span.double().T)[0]
    x, y = a @ U, b @ U; mx, my = x.mean(0), y.mean(0); X, Y = x - mx, y - my; n = len(x); eye = torch.eye(U.shape[1], dtype=a.dtype, device=a.device)
    reg = lambda S, l: S + l * S.trace() / len(S) * eye
    Sx, Sy, C = X.T @ X / n, Y.T @ Y / n, Y.T @ X / n
    if kind == "ridge":
        G = torch.linalg.solve(reg(Sx, max(ridge, 1e-2)), C.T).T
    else:
        if kind == "shuffled":
            C = Y[torch.randperm(n, generator=torch.Generator().manual_seed(seed)).to(a.device)].T @ X / n
        Sx, Sy = reg(Sx, ridge), reg(Sy, ridge)
        L, _, W = torch.linalg.svd(power(Sy, -.5) @ C @ power(Sx, -.5)); q = torch.ones(len(L), dtype=a.dtype, device=a.device); q[-1] = 1. if kind == "free" else torch.sign(torch.det(L @ W))
        G = power(Sy, .5) @ (L * q) @ W @ power(Sx, -.5)
    rest = (m - U @ (U.T @ m)) * (span is None)

    def edit(h):
        z = h.double() @ U
        return (h.double() + (my + (z - mx) @ G.T - z) @ U.T + rest).to(h)
    edit.G, edit.U, edit.mx, edit.my, edit.rest, edit.Sx = G, U, mx, my, rest, Sx          # for causal/maths.py
    return edit
