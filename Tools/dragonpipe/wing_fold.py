"""Cleaner folded wings, clip data only (mesh, weights, bone list stay). Per clip:
1. membrane bones go back between their two neighbour fingers (when the fan closes they drift past a finger and pull the skin through it); kept only
   where wing_self.py counts fewer crossings,
2. both wings turn outwards by one constant angle, the smallest that keeps them out of the body and the tail (wing_hits.py), half at the shoulder, half at the elbow.
usage: py wing_fold.py <in.glb> <out.glb> [clips=a,b] [max=12] [sleep=24] [place=1]"""
import sys, numpy as np
from scipy.spatial.transform import Rotation as Q
from glbskin import GlbRig, qmat
from mh_common import read, write, add_acc
from rigposes import Poser, unit
from wing_self import Wing
import wing_hits
from wing_apart import rodr


class Panels:
    """(membrane bone, finger a, finger b, share of b), neighbours by rest angle round the wrist (finger numbers are not always in fan order)"""
    def __init__(s, P):
        s.P = P; ix, H = P.ix, P.H; s.r = []; k = max(int(n.split('_')[2]) for n in P.n if n.startswith('wing_finger_'))
        for q in 'LR':
            h = H[ix['wing_hand_'+q]]; F = [f'wing_finger_{i}_0%d_{q}' for i in range(1, k+1)]; D = [unit(H[ix[f % 3]]-h) for f in F]; n = unit(np.linalg.svd(np.array(D))[2][2]); a0 = np.mean(D, 0); ang = lambda v: np.degrees(np.arctan2(n @ np.cross(a0, v), a0 @ v)); A = sorted((ang(d), f) for d, f in zip(D, F))
            for b in range(1, k+1):
                m = f'wing_membrane_{b}_0%d_{q}'
                if m % 1 not in ix or m % 2 not in ix: continue
                c = ang(H[ix[m % 2]]-h); lo = [x for x in A if x[0] <= c]; hi = [x for x in A if x[0] > c]
                if lo and hi: s.r += [(ix[m % j], ix[lo[-1][1] % j], ix[hi[0][1] % j], (c-lo[-1][0])/(hi[0][0]-lo[-1][0])) for j in (1, 2)]

    def fix(s, M):
        M = M.copy(); A = lambda i: M[i] @ np.linalg.inv(s.P.rest[i])
        for i, a, b, t in s.r:
            X, Y = A(a), A(b); p = np.r_[s.P.H[i], 1]; r = Q.from_matrix(X[:3, :3]); M[i, :3, :3] = (r*Q.from_rotvec((r.inv()*Q.from_matrix(Y[:3, :3])).as_rotvec()*t)).as_matrix() @ s.P.rest[i, :3, :3]; M[i, :3, 3] = ((1-t)*(X @ p)+t*(Y @ p))[:3]
        return M


def turn(P, M, th):
    """both wings outwards by th (radians): axis = square to the wing and the line between the shoulders"""
    M = M.copy(); ix = P.ix; X = unit(M[ix['wing_root_L'], :3, 3]-M[ix['wing_root_R'], :3, 3]); R = {}
    for q, sg in (('L', 1), ('R', -1)):
        u, f = ix['wing_upperarm_'+q], ix['wing_forearm_'+q]; tips = [i for n, i in ix.items() if n.startswith('wing_finger') and n.endswith('_'+q)]; ax = unit(np.cross(M[tips, :3, 3].mean(0)-M[u, :3, 3], sg*X)); r = rodr(ax, th/2)
        for b in (u, f):
            c = M[b, :3, 3].copy(); T = np.eye(4); T[:3, :3] = r; T[:3, 3] = c-r @ c; todo = [b]
            while todo: i = todo.pop(); M[i] = T @ M[i]; todo += [k for k, p in enumerate(P.par) if p == i]
    return M


def main(src, dst, clips='', max='12', place='1', sleep='24'):
    G = GlbRig(src); P = Poser(G); Z = Panels(P); W = Wing(G); pt = wing_hits.parts(G); g, b = read(src); b = bytearray(b); out = []; done = {}; hit = lambda Ms: np.sum([wing_hits.touch(pt, M @ G.ibm, True) for M in Ms], 0)          # (into the body or tail, wing into wing)
    for an in g['animations']:
        c = an['name']
        if clips and c not in clips.split(','): continue
        ch = {(x['target']['node'], x['target']['path']): x for x in an['channels']}; tin = an['samplers'][ch[G.joints[P.ix['wing_upperarm_L']], 'rotation']['sampler']]['input']; ts = G._cacc(tin).ravel(); Ms = [P.clip(c, float(t)) for t in ts]; New = Ms; note = c
        k = np.unique(np.linspace(0, len(ts)-1, 7).astype(int)); n = lambda L: sum(int(W.hits(L[i], q).sum()) for i in k for q in 'LR')//len(k); s0 = n(Ms)
        if place == '1' and s0 > 40:
            F = [Z.fix(M) for M in Ms]; s1 = n(F)
            if s1 < .93*s0: New = F; note += f' skins {s0}->{s1}'
        k = np.unique(np.linspace(0, len(ts)-1, 14).astype(int)); h0, w0 = hit([New[i] for i in k]); th = 0
        if h0 > 0:
            best = (h0, 0)
            for d in range(2, int(sleep if c == 'sleep' else max)+1, 2):          # a sleeping dragon may open wider, a walking one looks half in flight
                h, w = hit([turn(P, New[i], np.radians(d)) for i in k])
                if w > w0: break
                if h < .9*best[0]: best = (h, d)
                if h == 0: break
            if best[1]: th = np.radians(best[1]); New = [turn(P, M, th) for M in New]
            note += f' body {h0}->{best[0]} at {best[1]} deg'
        if New is Ms: continue
        A, B = np.stack(Ms), np.stack(New)
        for i, j in enumerate(G.joints):
            p = P.par[i]
            if p < 0: continue
            L0, L1 = (np.linalg.inv(X[:, p]) @ X[:, i] for X in (A, B))
            for path, v0, v1 in (('rotation', L0[:, :3, :3], L1[:, :3, :3]), ('translation', L0[:, :3, 3], L1[:, :3, 3])):
                if np.abs(v0-v1).max() < 1e-6: continue
                if path == 'rotation':
                    v1 = Q.from_matrix(v1).as_quat()
                    for f in range(1, len(v1)): v1[f] *= -1 if v1[f] @ v1[f-1] < 0 else 1
                an['samplers'].append(dict(input=tin, output=add_acc(g, b, v1.astype(np.float32), 5126, 'VEC4' if path == 'rotation' else 'VEC3'), interpolation='LINEAR'))
                if (j, path) in ch: ch[j, path]['sampler'] = len(an['samplers'])-1
                else: an['channels'].append(dict(sampler=len(an['samplers'])-1, target=dict(node=j, path=path)))
        out.append(note); done[c] = ts, New
    write(dst, g, b); print(src.replace('\\', '/').split('/')[-1], '|', '; '.join(out), flush=True)
    H = GlbRig(dst); R = Poser(H); assert H.jnames == G.jnames                               # what was written is what was measured
    for c, (ts, New) in done.items(): assert np.abs(np.stack([R.clip(c, float(t)) for t in ts])-np.stack(New)).max() < 2e-3, c


if __name__ == '__main__': main(sys.argv[1], sys.argv[2], **dict(a.split('=') for a in sys.argv[3:]))
