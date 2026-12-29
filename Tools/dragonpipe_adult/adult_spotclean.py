"""Last pass on a finished adult GLB (all LODs):
1. sliver triangles whose tiny atlas islands were never baked (pure black texels = dark slits on wings and body) take the colour of the surface round them
2. on low LODs the coarse eyeball shrinks until it fits inside the closed lids, so it does not poke through
usage: py adult_spotclean.py <in.glb> <out.glb>"""
import os, sys, io, pathlib
os.environ.setdefault('DRAGONPIPE_SPECIES', 'dragon_j_adult')
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent/'dragonpipe'), str(HERE)]
from glbskin import GlbRig
from mh_common import read, write, acc
from adult_eyes import compact, image
S = 4096


def main(src, dst, black=6, pts=60):
    G = GlbRig(src); g, b = read(src); b = bytearray(b); kinds = {i['name'].rsplit('_', 1)[1]: k for k, i in enumerate(g['images'])}; maps = {k: np.array(image(g, b, i)) for k, i in kinds.items()}
    base = maps['basecolor']; L = base[..., :3].astype(int).max(-1); bc = np.r_[np.random.default_rng(0).dirichlet((1, 1, 1), pts), np.eye(3)]; done = np.zeros((S, S), bool); ix = {n: i for i, n in enumerate(G.jnames)}
    for nm, m in G.meshes.items():
        at = g['meshes'][g['nodes'][m['node']]['mesh']]['primitives'][0]['attributes']; uv = acc(g, b, at['TEXCOORD_0'])*S; F = m['F']; q = np.clip(np.einsum('sk,tkc->tsc', bc, uv[F]).astype(int), 0, S-1); px = L[q[..., 1], q[..., 0]]; bad = (px <= black).any(1); c = m['P'][F].mean(1); ok = np.flatnonzero(~bad); hits = np.flatnonzero(bad); n0 = 0
        if len(hits):
            nb = ok[cKDTree(c[ok]).query(c[hits], 12)[1]]; mid = bc.shape[0]//2; rows = {k: M[q[..., 1], q[..., 0], :3] for k, M in maps.items() if k != 'normal'}
            ref = {k: np.median(r[nb].reshape(len(hits), -1, 3), axis=1) for k, r in rows.items()}
            for j, t in enumerate(hits):
                if ref['basecolor'][j].max() < 30: continue                    # really black surface
                n0 += 1; x, y = q[t].T
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        X, Y = np.clip(x+dx, 0, S-1), np.clip(y+dy, 0, S-1); z = L[Y, X] <= black; X, Y = X[z], Y[z]; done[Y, X] = True
                        for k, M in maps.items(): M[Y, X, :3] = (128, 128, 255) if k == 'normal' else np.rint(ref[k][j])
        ks = []; m['dom'] = m['J'][np.arange(len(m['J'])), m['W'].argmax(1)]
        for s in 'LR':
            e = ix[f'eye_{s}']; C = np.linalg.inv(G.ibm[e])[:3, 3]; R = np.linalg.norm(m['P'][m['dom'] == e]-C, axis=1); lid = np.isin(m['dom'], [ix[f'eyelid_{w}_{s}'] for w in ('upper', 'lower')]); f = F[lid[F].all(1)]
            if not len(f) or not len(R): continue
            P = m['P'][f]; smp = np.einsum('sk,tkc->tsc', bc, P).reshape(-1, 3); k = np.clip(1.015*np.percentile(R, 90)/np.percentile(np.linalg.norm(smp-C, axis=1), 2), 1, 1.16) if nm[-4:] in ('LOD2', 'LOD3') else 1; ks.append(round(float(k), 3)); ball = m['dom'] == e; m['P'][ball] = C+(m['P'][ball]-C)/k
        a = g['accessors'][at['POSITION']]; o = g['bufferViews'][a['bufferView']].get('byteOffset', 0)+a.get('byteOffset', 0); d = m['P'].astype(np.float32); b[o:o+d.nbytes] = d.tobytes(); a['min'], a['max'] = d.min(0).tolist(), d.max(0).tolist(); print(nm[-5:], 'black slivers', n0, 'of', len(F), 'eyeball shrunk by', ks)
    out = {}
    for k, i in kinds.items(): f = io.BytesIO(); Image.fromarray(maps[k]).save(f, 'PNG'); out[g['images'][i]['bufferView']] = f.getvalue()
    print('texels', int(done.sum())); write(dst, g, compact(g, bytes(b), out))


if __name__ == '__main__': main(*sys.argv[1:3])

