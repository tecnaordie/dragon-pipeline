"""Make both halves of a cut tooth rigid again after a weight relax smeared the jaw across it (hourglass strand in roar).
usage: DRAGONPIPE_SPECIES=dragon_j_adult py tooth_split.py <game.glb> x,y,z|auto [radius m]   (cut centre in GLB coordinates; edits in place)
auto = every pair of coincident cap centres (old mouth.py put both caps on one point, so solvers welded the halves again).
Inside the ball the mesh falls apart at the cut; each piece goes to the jaw or the head by its mean jaw weight, blended out to the rim."""
import sys, numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from mh_common import read, write, acc
from glbskin import GlbRig


def fix(path, centre, R=.022):
    names = GlbRig(path).jnames; g, b = read(path); b = bytearray(b)
    jw = [i for i, n in enumerate(names) if n == 'jaw' or n.startswith(('lip_lower', 'tongue'))]; bone = {True: names.index('jaw'), False: names.index('head')}
    for m in g['meshes']:
        pr = m['primitives'][0]; at = pr['attributes']; P, J, W = (acc(g, b, at[k]).copy() for k in ('POSITION', 'JOINTS_0', 'WEIGHTS_0')); F = acc(g, b, pr['indices']).reshape(-1, 3)
        ids = np.unique(np.round(P, 6), axis=0, return_inverse=True)[1].ravel(); n = len(P); tw = twins(P, F)
        for a, v in tw: ids[v] = ids.max()+1
        for c in ([P[a] for a, v in tw] if centre == 'auto' else [np.array(centre, float)]):
            ball(m['name'], P, J, W, F, ids, c, R, names, jw, bone)
        frac = (W*np.isin(J, jw)).sum(1)
        for a, v in tw:
            for i in (a, v): P[i, 1] += 1e-5 if frac[i] < .5 else -1e-5
        for k, A in (('POSITION', P), ('JOINTS_0', J), ('WEIGHTS_0', W)):
            a = g['accessors'][at[k]]; o = g['bufferViews'][a['bufferView']].get('byteOffset', 0)+a.get('byteOffset', 0); b[o:o+A.nbytes] = A.tobytes()
    write(path, g, b)


def twins(P, F):
    n = len(P); lo = max(0, n-400); use = np.bincount(F.ravel(), minlength=n); third = np.bincount(F[:, 2], minlength=n)
    fan = [v for v in range(lo, n) if use[v] >= 3 and use[v] == third[v]]
    return [(a, v) for a, v in zip(fan, fan[1:]) if v == a+1 and (P[a] == P[v]).all()]


def ball(name, P, J, W, F, ids, c, R, names, jw, bone):
        d = np.linalg.norm(P-c, axis=1); near = d < R
        t = ids[F[near[F].all(1)]]; n = ids.max()+1; lab = connected_components(coo_matrix((np.ones(2*len(t)), (np.r_[t[:, 0], t[:, 1]], np.r_[t[:, 1], t[:, 2]])), (n, n)), False)[1][ids]
        frac = (W*np.isin(J, jw)).sum(1); rows = []
        big = [q for q in np.unique(lab[near]) if (near & (lab == q) & (d < .6*R)).sum() >= 3]
        if len({bool(frac[near & (lab == q) & (d < .6*R)].mean() > .45) for q in big}) < 2: print(name, c.round(3).tolist(), 'still one piece, skipped'); return
        for q in np.unique(lab[near]):
            v = np.flatnonzero(near & (lab == q)); core = v[d[v] < .6*R]
            if len(v) < 3 or not len(core): continue
            s = bool(frac[core].mean() > .45); rows.append((len(v), round(float(frac[core].mean()), 2), s))
            k = np.clip((d[v]-.6*R)/(.4*R), 0, 1); k = k*k*(3-2*k)
            for i, a in zip(v, k):
                w = {}
                for x, y in list(zip(J[i], W[i]*a))+[(bone[s], 1-a)]: w[int(x)] = w.get(int(x), 0)+float(y)
                top = sorted(w.items(), key=lambda e: -e[1])[:4]; top += [(0, 0.)]*(4-len(top)); z = sum(e[1] for e in top)
                J[i] = [e[0] for e in top]; W[i] = [e[1]/z for e in top]
        print(name, c.round(3).tolist(), rows)


if __name__ == '__main__': fix(sys.argv[1], sys.argv[2] if sys.argv[2] == 'auto' else [float(x) for x in sys.argv[2].split(',')], *map(float, sys.argv[3:]))
