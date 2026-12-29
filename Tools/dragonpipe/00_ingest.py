"""Read the hero once, save arrays for later steps (positions, normals, uv, faces, weld ids)."""
import sys, json, io, time
import numpy as np
from mh_common import *
t0 = time.time()
g, b, p, n, uv, f = source()
print(json.dumps({k: g[k] for k in ('asset', 'nodes', 'materials', 'textures', 'images', 'samplers') if k in g}, indent=0)[:3000])
print('attrs', g['meshes'][0]['primitives'][0]['attributes'], 'bufferViews', len(g['bufferViews']))
np.save(WORK / 'p.npy', p.astype(np.float32)); np.save(WORK / 'n.npy', n.astype(np.float32))
np.save(WORK / 'uv.npy', uv.astype(np.float32)); np.save(WORK / 'f.npy', f.astype(np.int32))
key = np.round(p.astype(np.float64) * 1e6).astype(np.int64)
uk, wid = np.unique(key, axis=0, return_inverse=True); wid = wid.ravel().astype(np.int32)
np.save(WORK / 'wid.npy', wid)
print('verts', len(p), 'welded', len(uk), 'tris', len(f), 'bbox', p.min(0), p.max(0), f'{time.time()-t0:.1f}s')
# base colour per vertex (for locating the painted eyes / mouth line)
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
mat = g['materials'][0]['pbrMetallicRoughness']; ti = mat['baseColorTexture']['index']; im = g['images'][g['textures'][ti]['source']]
v = g['bufferViews'][im['bufferView']]; img = Image.open(io.BytesIO(b[v['byteOffset']:v['byteOffset'] + v['byteLength']])).convert('RGB')
W_, H_ = img.size; arr = np.asarray(img)
px = np.clip((uv[:, 0] % 1) * W_, 0, W_ - 1).astype(int); py = np.clip((uv[:, 1] % 1) * H_, 0, H_ - 1).astype(int)
col = arr[py, px]
np.save(WORK / 'vcol.npy', col)
print('texture', img.size, f'{time.time()-t0:.1f}s')
