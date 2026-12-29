"""Paint the needle triangles the texture bake missed (pure black texels = black slivers on the skin): colour, ORM and normal texels are copied from the nearest baked triangle.
usage: DRAGONPIPE_SPECIES=dragon_j_adult py black_tris.py <game.glb>  (in place)"""
import sys, io, pathlib, numpy as np
sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]/'dragonpipe_adult'))
from PIL import Image
from scipy.spatial import cKDTree
from mh_common import read, write, acc
from mouth import replace
Image.MAX_IMAGE_PIXELS = None
p = sys.argv[1]; g, b = read(p); b = bytes(b); tail = bytearray(); mat = g['materials'][g['meshes'][0]['primitives'][0]['material']]; pbr = mat['pbrMetallicRoughness']; img = {}
for t in (pbr['baseColorTexture'], pbr.get('metallicRoughnessTexture'), mat.get('normalTexture')):
    if t is None: continue
    im = g['images'][g['textures'][t['index']]['source']]; v = g['bufferViews'][im['bufferView']]; o = v.get('byteOffset', 0); assert im['mimeType'] == 'image/png'; img[im['bufferView']] = np.array(Image.open(io.BytesIO(bytes(b[o:o+v['byteLength']]))).convert('RGB'))
keys = list(img); base = img[keys[0]].copy(); N = base.shape[0]; todo = []
at = lambda I, q: I[(q[..., 1]*I.shape[0]).astype(int) % I.shape[0], (q[..., 0]*I.shape[1]).astype(int) % I.shape[1]]
for me in g['meshes']:
    pr = me['primitives'][0]; P = acc(g, b, pr['attributes']['POSITION']); uv = acc(g, b, pr['attributes']['TEXCOORD_0']) % 1; F = acc(g, b, pr['indices']).reshape(-1, 3).astype(int); c = P[F].mean(1); T = uv[F]
    pts = np.stack([T.mean(1)]+[.6*T[:, i]+.2*(T[:, (i+1) % 3]+T[:, (i+2) % 3]) for i in range(3)], 1); blk = (at(base, pts).astype(int).sum(2) == 0).any(1); ok = np.flatnonzero(~blk); n = cKDTree(c[ok]).query(c[blk], 3)[1]; print(me['name'], 'unbaked triangles', int(blk.sum()), 'of', len(F))
    todo.append((T[blk], T[ok[n]].mean(2)))
for k, I in img.items():
    S = I.shape[0]; src = I.copy()
    for T, q in todo:
        for t, s in zip(T*S-.5, q):
            lo, hi = np.floor(t.min(0)-1).astype(int), np.ceil(t.max(0)+1).astype(int); X, Y = np.meshgrid(np.arange(lo[0], hi[0]+1), np.arange(lo[1], hi[1]+1)); X, Y = X.ravel() % S, Y.ravel() % S
            e = src[Y, X].astype(int).sum(1) == 0 if k == keys[0] else base[(Y*N//S), (X*N//S)].astype(int).sum(1) == 0; I[Y[e], X[e]] = np.median(at(src, s).astype(float), 0)
    bio = io.BytesIO(); Image.fromarray(I).save(bio, 'PNG'); tail += bytes(-(len(b)+len(tail)) % 4); g['bufferViews'][k] = dict(buffer=0, byteOffset=len(b)+len(tail), byteLength=bio.tell()); tail += bio.getvalue()
write(p, g, replace(g, b+bytes(tail), {}))
