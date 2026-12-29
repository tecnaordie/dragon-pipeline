"""Close small open boundary loops near a point (both windings, one mouth-lining texel). In place, all LODs.
usage: DRAGONPIPE_SPECIES=dragon_j_adult py hole_fill.py <game.glb> cx,cy,cz radius r,g,b"""
import sys, io, pathlib, numpy as np
sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]/'dragonpipe_adult'))
from PIL import Image
from glbskin import GlbRig
from mh_common import write, acc
from mouth import replace
p = sys.argv[1]; c = np.array([float(x) for x in sys.argv[2].split(',')]); R = float(sys.argv[3]); want = np.array([float(x) for x in sys.argv[4].split(',')]); G = GlbRig(p); g = G.g; swap = {}
v = g['bufferViews'][g['images'][g['textures'][g['materials'][0]['pbrMetallicRoughness']['baseColorTexture']['index']]['source']]['bufferView']]; o = v.get('byteOffset', 0); img = np.asarray(Image.open(io.BytesIO(bytes(G.b[o:o+v['byteLength']]))).convert('RGB')).astype(float); N = img.shape[0]
for me in g['meshes']:
    pr = me['primitives'][0]; at = pr['attributes']; A = {k: acc(g, G.b, i).copy() for k, i in at.items()}; F = acc(g, G.b, pr['indices']).reshape(-1, 3); it = F.dtype; F = F.astype(np.int64); P = A['POSITION'].astype(float)
    _, first, w = np.unique(np.round(P/1e-6).astype(np.int64), axis=0, return_index=True, return_inverse=True); f = w.ravel()[F]; e = np.r_[f[:, :2], f[:, 1:], f[:, [2, 0]]]; u, inv, k = np.unique(np.sort(e, 1), axis=0, return_inverse=True, return_counts=True); nxt = {int(a): int(b) for a, b in e[k[inv.ravel()] == 1]}
    near = np.flatnonzero(np.linalg.norm(P-c, axis=1) < 3*R); uv = A['TEXCOORD_0'][near] % 1; best = uv[np.linalg.norm(img[(uv[:, 1]*N).astype(int) % N, (uv[:, 0]*N).astype(int) % N]-want, axis=1).argmin()]; seen = set(); tris = []; add = []; n0 = len(P)
    for s in list(nxt):
        loop = []; x = s
        while x in nxt and x not in seen: seen.add(x); loop.append(x); x = nxt[x]
        if x != s or not 3 <= len(loop) <= 60: continue
        V = first[loop]; m = P[V].mean(0)
        if np.linalg.norm(m-c) > R or np.linalg.norm(P[V]-m, axis=1).max() > R: continue
        idx = np.r_[V, V[np.linalg.norm(P[V]-m, axis=1).argmin()]]; k_ = len(idx); mid = n0+k_-1; ring = n0+np.arange(k_-1); t = np.stack([np.roll(ring, -1), ring, np.full(k_-1, mid)], 1); tris += [t, t[:, ::-1]]; pos = P[idx].copy(); pos[-1] = m; add.append((idx, pos)); n0 += k_; print(me['name'], 'closed loop', len(loop), m.round(3))
    if not add: continue
    idx = np.concatenate([a for a, _ in add])
    for kk in A:
        x = A[kk][idx].copy()
        if kk == 'POSITION': x = np.concatenate([b for _, b in add]).astype(np.float32)
        if kk == 'TEXCOORD_0': x[:] = best
        swap[at[kk]] = np.concatenate([A[kk], x])
    assert n0 <= np.iinfo(it).max; swap[pr['indices']] = np.concatenate([F, *tris]).ravel().astype(it)
write(p, g, replace(g, bytes(G.b), swap))
