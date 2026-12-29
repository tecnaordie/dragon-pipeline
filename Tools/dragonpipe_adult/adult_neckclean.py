"""Take neck influence off the wing arms and flanks behind the neck root (it drags the arm along when the neck curls); smooth ramp, all LODs.
usage: py adult_neckclean.py <in.glb> <out.glb> [side=.10] [back=.13]"""
import os, sys
os.environ.setdefault('DRAGONPIPE_SPECIES', 'dragon_j_adult')
import numpy as np, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]/'dragonpipe'))
from glbskin import GlbRig
from mh_common import read, write
src, dst = sys.argv[1:3]; o = dict(side=.10, back=.13, **{}); o.update({k: float(v) for k, v in (x.split('=') for x in sys.argv[3:])})
G = GlbRig(src); g, b = read(src); b = bytearray(b); H = {n: np.linalg.inv(m)[:3, 3] for n, m in zip(G.jnames, G.ibm)}; neck = np.array([n.startswith('neck') for n in G.jnames]); sp3 = G.jnames.index('spine_03'); z0 = H['neck_01'][2]
sm = lambda t: (lambda t: t*t*(3-2*t))(np.clip(t, 0, 1))
def put(i, arr):
    a = g['accessors'][i]; v = g['bufferViews'][a['bufferView']]; assert not v.get('byteStride') or v['byteStride'] == arr.itemsize*arr.shape[1]; off = v.get('byteOffset', 0)+a.get('byteOffset', 0); b[off:off+arr.nbytes] = arr.tobytes()
for nm, m in G.meshes.items():
    at = g['meshes'][g['nodes'][m['node']]['mesh']]['primitives'][0]['attributes']; X, J, W = m['P'], m['J'].copy(), m['W'].astype(np.float64).copy(); isn = neck[J]; nw = (W*isn).sum(1)
    cut = sm((np.abs(X[:, 0])-o['side'])/.05)*sm((z0-.01-X[:, 2])/o['back']); W2 = W*np.where(isn, 1-cut[:, None], 1.); lost = 1-W2.sum(1); rest = (W2*~isn).sum(1); has = rest > .02
    W2[has] += (W2*~isn)[has]*(lost/np.maximum(rest, 1e-9))[has, None]
    for i in np.flatnonzero(~has & (lost > 1e-4)): k = W[i].argmin(); J[i, k] = sp3; W2[i, k] = lost[i]
    W2 /= W2.sum(1)[:, None]; acj, acw = (g['accessors'][at[k]] for k in ('JOINTS_0', 'WEIGHTS_0')); assert acw['componentType'] == 5126 and 'JOINTS_1' not in at
    put(at['JOINTS_0'], J.astype({5121: np.uint8, 5123: np.uint16}[acj['componentType']])); put(at['WEIGHTS_0'], W2.astype(np.float32)); print(nm, 'verts cleaned', int((nw*cut > .02).sum()))
write(dst, g, b)
