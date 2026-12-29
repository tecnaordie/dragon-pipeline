"""Skin triangles that got mouth-interior colour in the bake: give them clean skin from the same body (planar mirrored UV, true scale size). All LODs, in place.
usage: DRAGONPIPE_SPECIES=dragon_j_adult py skin_retex.py <game.glb> cx,cy,cz radius [hue_limit]"""
import sys, io, pathlib, numpy as np
sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]/'dragonpipe_adult'))
from PIL import Image
from glbskin import GlbRig
from mh_common import write, acc
from mouth import replace
from lid_rebuild import patch, ray_r
p = sys.argv[1]; c = np.array([float(x) for x in sys.argv[2].split(',')]); R = float(sys.argv[3]); lim = float(sys.argv[4]) if len(sys.argv) > 4 else .06; G = GlbRig(p); g = G.g; mat = g['materials'][g['meshes'][0]['primitives'][0]['material']]
v = g['bufferViews'][g['images'][g['textures'][mat['pbrMetallicRoughness']['baseColorTexture']['index']]['source']]['bufferView']]; o = v.get('byteOffset', 0); img = np.asarray(Image.open(io.BytesIO(bytes(G.b[o:o+v['byteLength']]))).convert('RGB')); N = img.shape[0]; swap = {}; uvp = None
chroma = lambda x: x/np.maximum(x.sum(-1, keepdims=True), 1)
for me in g['meshes']:
    pr = me['primitives'][0]; at = pr['attributes']; A = {k: acc(g, G.b, i).copy() for k, i in at.items()}; F = acc(g, G.b, pr['indices']).reshape(-1, 3).astype(np.int64); P = A['POSITION'].astype(float); uv = A['TEXCOORD_0'] % 1; T = uv[F]; cen = P[F].mean(1); d = np.linalg.norm(cen-c, axis=1); fn = np.cross(P[F[:, 1]]-P[F[:, 0]], P[F[:, 2]]-P[F[:, 0]]); fn /= np.linalg.norm(fn, axis=1, keepdims=True)+1e-12
    dom = A['JOINTS_0'][np.arange(len(P)), A['WEIGHTS_0'].argmax(1)]; bad = {i for i, n in enumerate(G.jnames) if n.startswith(('tongue', 'eye'))}
    pts = np.stack([T.mean(1)]+[.7*T[:, i]+.15*(T[:, (i+1) % 3]+T[:, (i+2) % 3]) for i in range(3)], 1); col = img[(pts[..., 1]*N).astype(int) % N, (pts[..., 0]*N).astype(int) % N].astype(float)
    out = (fn@np.array([0, -.8, .35]) > .1) & ~np.isin(dom, list(bad))[F].any(1)      # facing down / forward: chin skin, not the mouth floor
    k = np.flatnonzero((d < R) & out & (cen[:, 1] < c[1]+.4*R)) ; clear = np.array([not np.isfinite(ray_r(fn[i][None], P[near]-cen[i]-fn[i]*1e-4, np.arange(len(near)).reshape(-1, 3))[0]) for i in k for near in [F[(np.linalg.norm(cen-cen[i], axis=1) < .05)].ravel()]]); k = k[clear]
    ref = np.median(col[(d > R) & (d < 1.6*R) & out].reshape(-1, 3), 0); hit = k[(np.linalg.norm(chroma(col[k])-chroma(ref), axis=2) > lim).any(1)]
    wp = np.unique(np.round(P/1e-6).astype(np.int64), axis=0, return_inverse=True)[1].ravel()[F]      # take the seams and islands between the hits along: grow 3 rings, shrink 1
    grow = lambda h: np.flatnonzero(np.isin(wp, wp[h]).any(1)); h_ = grow(grow(grow(hit))); rest = np.setdiff1d(np.arange(len(F)), h_); hit = np.intersect1d(np.setdiff1d(h_, grow(rest)), k)
    if uvp is None: q = (d < 3*R) & out; uvp = patch(img, uv, F[q], cen[q], [c], R/1.45, ref, P)
    c0, hs, dens = uvp; w, inv = np.unique(F[hit], return_inverse=True); n0 = len(P); F[hit] = inv.reshape(-1, 3)+n0
    # ponytail: planar projection along the mean normal, fine for a small chin patch; unwrap properly if a whole head ever needs it
    m = fn[hit].mean(0) if len(hit) else np.array([0, 0, 1.]); m /= np.linalg.norm(m); a1 = np.cross([0, 1, 0], m); a1 /= np.linalg.norm(a1); a2 = np.cross(m, a1); q = np.stack([(P[w]-c)@a1, (P[w]-c)@a2], 1)*dens/(2*hs); tri = 1-abs((q+100.5) % 2-1)
    for kk in A: A[kk] = np.concatenate([A[kk], (c0+hs*(2*tri-1)).astype(np.float32) if kk == 'TEXCOORD_0' else A[kk][w]]); swap[at[kk]] = A[kk]
    it = acc(g, G.b, pr['indices']).dtype; assert len(P)+len(w) <= np.iinfo(it).max; swap[pr['indices']] = F.ravel().astype(it); print(me['name'], 'retextured', len(hit), 'triangles')
write(p, g, replace(g, bytes(G.b), swap))
