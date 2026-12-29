"""Cut teeth that are fused from the upper to the lower jaw (they pull into strands when the mouth opens): the stretched strip is removed, both ends get
caps and each half becomes rigid. All LODs, no new vertices.
usage: py adult_teethcut.py <in.glb> <out.glb> [stretch=1.7] [corner=.012]      corner = metres round the mouth corners where the skin must stay connected"""
import os, sys, pathlib
os.environ.setdefault('DRAGONPIPE_SPECIES', 'dragon_j_adult')
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]/'dragonpipe'))
from glbskin import GlbRig
from rigposes import Poser, skin
from mh_common import read, write
import tooth_split


def loops(F):
    """boundary loops (vertex cycles, reversed so that a cap faces outwards)"""
    e = {(a, b) for t in F for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}; nxt = {}
    for a, b in e:
        if (b, a) not in e: nxt.setdefault(b, []).append(a)
    return nxt


def main(src, dst, stretch=1.7, corner=.012):
    G = GlbRig(src); P_ = Poser(G); g, b = read(src); b = bytearray(b); J = G.jnames; ix = {n: i for i, n in enumerate(J)}; H = {n: np.linalg.inv(m)[:3, 3] for n, m in zip(J, G.ibm)}; low = np.array([n == 'jaw' or n.startswith(('lip_lower', 'tongue')) for n in J]); face = np.array([n in ('head', 'jaw') or n.startswith(('lip', 'tongue', 'cheek')) for n in J]); W = P_.clip('roar', 1.2)@G.ibm
    def put(i, arr): a = g['accessors'][i]; off = g['bufferViews'][a['bufferView']].get('byteOffset', 0)+a.get('byteOffset', 0); b[off:off+arr.nbytes] = arr.tobytes()
    for nm, m in G.meshes.items():
        need, r_ = {'Proxy': (8, .014), '_LOD1': (8, .015), '_LOD2': (5, .017), '_LOD3': (4, .022)}[nm[-5:]]; P, F = m['P'], m['F'].copy(); _, u = np.unique(np.round(P, 6), axis=0, return_inverse=True); u = u.ravel(); n = u.max()+1; X = np.zeros((n, 3)); X[u] = P; fr = np.zeros(n); fr[u] = (m['W']*low[m['J']]).sum(1); fa = np.zeros(n); fa[u] = (m['W']*face[m['J']]).sum(1); Q = np.zeros((n, 3)); Q[u] = skin(m, W); U = u[F]
        e = np.stack([U, np.roll(U, -1, 1)], -1); s = np.linalg.norm(Q[e[..., 0]]-Q[e[..., 1]], axis=-1)/np.maximum(np.linalg.norm(X[e[..., 0]]-X[e[..., 1]], axis=-1), 5e-4); cen = X[U].mean(1); far = np.min([np.linalg.norm(cen-H[f'lip_corner_{q}'], axis=1) for q in 'LR'], 0) > corner
        spread = fr[U].max(1)-fr[U].min(1); zc = min(H['lip_corner_L'][2], H['lip_corner_R'][2]); inside = (fa[U] > .9).all(1) & far & (cen[:, 2] > zc-.004); bad = inside & (s.max(1) > stretch) & (spread > .12)
        tri = np.flatnonzero(bad)
        if not len(tri): print(nm, 'nothing fused'); continue
        k = coo_matrix((np.ones(2*len(tri)), (np.r_[U[tri, 0], U[tri, 1]], np.r_[U[tri, 1], U[tri, 2]])), (n, n)); lab = connected_components(k, False)[1][U[tri, 0]]; kept = np.ones(len(F), bool); kept[tri] = False; new = []; info = []; D = np.zeros((len(P), len(J))); np.add.at(D, (np.arange(len(P))[:, None], m['J']), m['W']); snap = np.zeros(n)-1
        for l in np.unique(lab):
            t = tri[lab == l]
            if len(t) < need: kept[t] = True; continue
            rep = {}; [rep.setdefault(int(u[v]), int(v)) for v in F[t].ravel()]; nb = loops(U[t]); nxt = {a: q[0] for a, q in nb.items()}; got = 0
            # the hole is the border of the strip itself, walked the same way as the removed faces ran
            seen = set(); fw = {}; es = {(x, y) for r in U[t] for x, y in ((r[0], r[1]), (r[1], r[2]), (r[2], r[0]))}
            for x, y in es:
                if (y, x) not in es: fw.setdefault(x, []).append(y)
            for st in list(fw):
                if st in seen: continue
                cyc = [st]; seen.add(st); c = fw[st][0]
                while c not in seen and c in fw: cyc.append(c); seen.add(c); c = fw[c][0]
                hi = np.array([fr[c] > .5 for c in cyc])
                # one side only: each run of the border on the same jaw is capped for itself
                for sd in (True, False):
                    run = [c for c, h in zip(cyc, hi) if h == sd]
                    for i in range(1, len(run)-1): new.append([rep[run[0]], rep[run[i]], rep[run[i+1]]]); got += 1
            info.append((t, new[len(new)-got:] if got else [], X[np.unique(U[t])].mean(0)))
        nJ, nW = m['J'].copy(), m['W'].astype(np.float32).copy(); jw = np.flatnonzero(low); good = []; caps = []
        for t, cp, c in info:                                     # a cut that does not free two halves is undone (it was mouth lining, not a tooth); LOD3 keeps it
            k2 = kept.copy(); k2[tri] = True; k2[t] = False; F2 = np.r_[F[k2], np.array(cp, F.dtype).reshape(-1, 3)]; b4 = nW.copy(); tooth_split.ball(nm[-5:], P, nJ, nW, F2, u.copy(), c, r_, J, jw, {True: ix['jaw'], False: ix['head']})
            if nm.endswith('LOD3') or (nW != b4).any(): good.append((len(t), len(cp), c.round(3).tolist())); caps += cp
            else: kept[t] = True
        info = good; F2 = np.r_[F[kept], np.array(caps, F.dtype).reshape(-1, 3)][:len(F)]
        at = g['meshes'][g['nodes'][m['node']]['mesh']]['primitives'][0]; ai = g['accessors'][at['indices']]
        put(at['indices'], F2.ravel().astype({5125: np.uint32, 5123: np.uint16}[ai['componentType']])); ai['count'] = F2.size; [ai.pop(q, None) for q in ('min', 'max')]; at = at['attributes']; put(at['JOINTS_0'], nJ.astype({5121: np.uint8, 5123: np.uint16}[g['accessors'][at['JOINTS_0']]['componentType']])); put(at['WEIGHTS_0'], nW.astype(np.float32)); print(nm, 'strips (faces cut, cap faces, place)', info)
    write(dst, g, b)


if __name__ == '__main__': main(*sys.argv[1:3], *map(float, sys.argv[3:]))
