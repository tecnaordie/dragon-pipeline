"""Loose shells (scales, spikes, teeth) that drift away from the surface they sit on. The edge-stretch gate cannot see
them because no edge connects them to the body. usage: py islands.py <game.glb>...   module: fix(P, F, J, W, mats)"""
import sys, numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from glbskin import GlbRig
from rigposes import pose_tracks, skin


def shells(P, F):
    _, ids = np.unique(P, axis=0, return_inverse=True); ids = ids.ravel(); n = ids.max()+1; T = ids[F]
    lab = connected_components(coo_matrix((np.ones(2*len(T)), (np.r_[T[:, 0], T[:, 1]], np.r_[T[:, 1], T[:, 2]])), (n, n)), directed=False)[1][ids]
    used = np.zeros(len(P), bool); used[F] = True; lab = np.where(used, lab, -1); return lab, np.bincount(lab[used])


def drift(P, F, J, W, mats, skip=(), limit=.006):
    """[(shell, vertices, growth as part of the body size, worst pose index, contact host vertices)]"""
    size = np.ptp(P, axis=0).max(); lab, cnt = shells(P, F); main = cnt.argmax(); out = []
    Q = np.stack([skin(dict(P=P, J=J, W=W), M) for M in mats])
    for c in np.flatnonzero(cnt):
        if c == main or cnt[c] > .1*len(P): continue
        v = np.flatnonzero(lab == c); dom = J[v, W[v].argmax(1)]
        if np.isin(dom, skip).mean() > .2: continue
        big = np.flatnonzero((lab >= 0) & (lab != c) & (cnt[lab] > cnt[c]))
        near = big[np.linalg.norm(P[big]-P[v].mean(0), axis=1) < np.linalg.norm(P[v]-P[v].mean(0), axis=1).max()+.03*size]
        if not len(near): continue
        d, i = cKDTree(P[near]).query(P[v]); k = np.argsort(d)[:max(3, len(v)//10)]; a, b = v[k], near[i[k]]
        g = np.median(np.linalg.norm(Q[:, a]-Q[:, b], axis=2)-d[k], axis=1)/size
        if g.max() > limit: out.append((int(c), v, float(g.max()), int(g.argmax()), b))
    return out


def fix(P, F, J, W, mats, skip=()):
    """bind a drifting shell rigidly to the skin it touches"""
    J, W = J.copy(), W.copy(); done = []
    for _ in range(3):
        bad = drift(P, F, J, W, mats, skip)
        if not bad: break
        for c, v, g, k, host in bad:
            f = np.zeros(int(J.max())+1); np.add.at(f, J[host], W[host]); o = np.argsort(-f)[:4]; J[v] = o; W[v] = f[o]/f[o].sum(); done.append((c, len(v), round(g, 4)))
    return J, W, done


def face_bones(names): return [i for i, n in enumerate(names) if n.startswith(('eye', 'tongue', 'lip', 'jaw', 'head'))]     # upper teeth leave the tongue in a roar: correct


def clip_mats(G):      # poses plus three frames of every clip
    r = G.parent.get(G.joints[0]); return [m[0] for m in pose_tracks(G).values()] + [G.skin_mats(c, G.duration(c)*t) for c in G.anims for t in (.25, .5, .75)]


if __name__ == '__main__':
    for p in sys.argv[1:]:
        G = GlbRig(p); keys = list(pose_tracks(G))+[f'{c}@{t}' for c in G.anims for t in (.25, .5, .75)]; M = clip_mats(G)
        for k, m in G.meshes.items():
            b = drift(m['P'], m['F'], m['J'], m['W'], M, face_bones(G.jnames))
            print(k, len(b), [(len(v), round(g*100, 2), keys[i], G.jnames[np.bincount(m['J'][v, m['W'][v].argmax(1)]).argmax()], P.round(2).tolist()) for c, v, g, i, h in sorted(b, key=lambda x: -x[2])[:4] for P in [m['P'][v].mean(0)]], flush=True)
