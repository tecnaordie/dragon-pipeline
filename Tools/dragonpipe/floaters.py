"""Find mesh islands that touch nothing (shards hanging in the air). usage: py floaters.py <game.glb>...
module: floaters(P, F) -> bool per triangle"""
import sys, numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from glbskin import GlbRig


def floaters(P, F, gap=.004):
    size = np.ptp(P, axis=0).max(); _, ids = np.unique(P, axis=0, return_inverse=True); ids = ids.ravel(); n = ids.max()+1; T = ids[F]
    lab = connected_components(coo_matrix((np.ones(2*len(T)), (np.r_[T[:, 0], T[:, 1]], np.r_[T[:, 1], T[:, 2]])), (n, n)), directed=False)[1][ids]
    S = np.concatenate([P[F].mean(1), P[F].reshape(-1, 3)]); SL = np.tile(lab[F[:, 0]], 1); SL = np.r_[SL, np.repeat(SL, 3)]
    tris = np.bincount(lab[F[:, 0]], minlength=lab.max()+1); bad = np.zeros(lab.max()+1, bool); out = []
    for c in np.flatnonzero((tris > 0) & (tris < .01*len(F))):
        o = SL != c; m = SL == c; d = cKDTree(S[o]).query(S[m])[0].min()/size
        if d > gap: bad[c] = True; out.append((int(tris[c]), round(float(d), 4), S[m].mean(0).round(3).tolist()))
    return bad[lab[F[:, 0]]], out


if __name__ == '__main__':
    for p in sys.argv[1:]:
        for k, m in GlbRig(p).meshes.items(): print(k, floaters(m['P'], m['F'])[1][:8], flush=True)
