"""Generic stretch helpers (numpy/scipy). Nothing here is model specific: pass in the rig arrays.
  fk_skin(par, LOCAL, REST, t, q)   -> skin matrices [NB,3,4] from per-bone local TRS of one frame (glTF convention, parent space)
  sample_frames(clips, n)           -> [(clip, frame_idx)] evenly spaced, >= n per clip
  edge_list(F, wid)                 -> unique welded edges
  max_edge_ratio(...)               -> per-edge max (posed/rest length) over frames
  relax_weights(...)                -> adaptive Laplacian relaxation of skin weights on stretched regions only"""
import numpy as np, scipy.sparse as sp


def qm(q):
    x, y, z, w = q.T
    R = np.empty((len(q), 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z); R[:, 0, 1] = 2 * (x * y - z * w); R[:, 0, 2] = 2 * (x * z + y * w)
    R[:, 1, 0] = 2 * (x * y + z * w); R[:, 1, 1] = 1 - 2 * (x * x + z * z); R[:, 1, 2] = 2 * (y * z - x * w)
    R[:, 2, 0] = 2 * (x * z - y * w); R[:, 2, 1] = 2 * (y * z + x * w); R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def fk_skin(par, REST_inv, t, q):
    NB = len(par); M = np.tile(np.eye(4), (NB, 1, 1)); M[:, :3, :3] = qm(q); M[:, :3, 3] = t; W = np.empty_like(M)
    for i in range(NB): W[i] = M[i] if par[i] < 0 else W[par[i]] @ M[i]
    return np.einsum('bij,bjk->bik', W, REST_inv)[:, :3, :]


def sample_frames(clips, names, n=8):
    out = []
    for c in names:
        nf = len(clips[c + '__t']); out += [(c, int(f)) for f in np.unique(np.linspace(0, nf - 1, min(n, nf)).round().astype(int))]
    return out


def edge_list(F, wid):
    Fw = wid[F]; e = np.r_[Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]]; e = e[e[:, 0] != e[:, 1]]
    return np.unique(np.sort(e, 1), axis=0)


def pose_verts(P, J, W, S):
    Mb = np.zeros((len(P), 3, 4), np.float32)
    for k in range(4): Mb += W[:, k, None, None] * S[J[:, k]]
    return np.einsum('vij,vj->vi', Mb[:, :, :3], P) + Mb[:, :, 3]


def max_edge_ratio(P, J, W, E, L0, skins):
    """skins: list of [NB,3,4] float32. Returns (rmax per edge, per-frame worst-edge counts >3)"""
    rmax = np.zeros(len(E), np.float32)
    for S in skins:
        Q = pose_verts(P, J, W, S); r = np.linalg.norm(Q[E[:, 0]] - Q[E[:, 1]], axis=1) / L0
        np.maximum(rmax, r, out=rmax)
    return rmax


def top4(Wm):
    C = Wm.tocoo(); r, c, v = C.row, C.col, C.data; o = np.lexsort((-v, r)); r, c, v = r[o], c[o], v[o]
    start = np.searchsorted(r, np.arange(Wm.shape[0])); rank = np.arange(len(r)) - start[r]; k = rank < 4
    J4 = np.zeros((Wm.shape[0], 4), np.uint16); W4 = np.zeros((Wm.shape[0], 4), np.float32); J4[r[k], rank[k]] = c[k]; W4[r[k], rank[k]] = v[k]
    W4 /= np.maximum(W4.sum(1, keepdims=True), 1e-9); return J4, W4


def relax_weights(J, W, E, bad_edges, nb, frozen=None, hops=2, passes=6, keep=0.5):
    """Smooth weights over the neighbourhood (hops) of stretched edges only; frozen verts never change."""
    NV = len(J); rows = np.repeat(np.arange(NV), 4)
    Wm = sp.csr_matrix((W.ravel(), (rows, J.ravel().astype(np.int64))), shape=(NV, nb)); Wm.sum_duplicates()
    A = sp.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(NV, NV)).tocsr()
    Ar = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    sel = np.zeros(NV, bool); sel[E[bad_edges].ravel()] = True
    for _ in range(hops): sel = sel | ((A @ sel.astype(np.float32)) > 0)
    if frozen is not None: sel &= ~frozen
    D = sp.diags(sel.astype(np.float32)); I = sp.diags((~sel).astype(np.float32))
    for _ in range(passes):
        Wm = D @ (keep * Wm + (1 - keep) * (Ar @ Wm)) + I @ Wm; Wm.data[Wm.data < 2e-3] = 0; Wm.eliminate_zeros()
    J4, W4 = top4(Wm.tocsr()); return J4, W4, int(sel.sum())


def relax_weights_implicit(J, W, E, bad_edges, nb, frozen=None, hops=12, tau=400.0, tol=1e-4):
    """Implicit diffusion (I + tau*L) x = x0 on the region around stretched edges, Dirichlet outside (frozen/rest verts keep their weights).
    One solve gives a smoothing width of ~sqrt(2*tau) edges, which iterated averaging cannot reach (needs ~tau passes)."""
    import scipy.sparse.linalg as sla
    NV = len(J); rows = np.repeat(np.arange(NV), 4)
    Wm = sp.csr_matrix((W.ravel(), (rows, J.ravel().astype(np.int64))), shape=(NV, nb)); Wm.sum_duplicates()
    A = sp.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(NV, NV)).tocsr()
    sel = np.zeros(NV, bool); sel[E[bad_edges].ravel()] = True
    for _ in range(hops): sel = sel | ((A @ sel.astype(np.float32)) > 0)
    if frozen is not None: sel &= ~frozen
    S = np.flatnonzero(sel); O = np.flatnonzero(~sel)
    deg = np.asarray(A.sum(1)).ravel(); L = sp.diags(deg) - A
    ASS = (sp.identity(len(S)) + tau * L[S][:, S]).tocsc(); AO = A[S][:, O]
    W0 = Wm[S]; cols = np.unique(W0.indices) if len(W0.indices) else np.array([], int)
    Wc = Wm.tocsc(); out = sp.lil_matrix((len(S), nb)); res = {}
    M = sla.LinearOperator(ASS.shape, matvec=sp.diags(1 / ASS.diagonal()).dot)
    for c in cols:
        b = W0[:, c].toarray().ravel() + tau * (AO @ Wc[O][:, c].toarray().ravel()) if False else W0[:, c].toarray().ravel() + tau * (AO @ Wc[:, c].toarray().ravel()[O])
        x, info = sla.cg(ASS, b, rtol=tol, maxiter=2000, M=M); res[c] = np.clip(x, 0, None)
    new = sp.csr_matrix((np.concatenate([res[c] for c in cols]), (np.concatenate([np.arange(len(S))] * len(cols)), np.repeat(cols, len(S)))), shape=(len(S), nb))
    new.data[new.data < 2e-3] = 0; new.eliminate_zeros()
    Wn = Wm.tolil(); Wn[S] = new; J4, W4 = top4(Wn.tocsr()); return J4, W4, int(len(S))
