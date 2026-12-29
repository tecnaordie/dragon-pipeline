"""New eyelids must keep the body: same triangles in space, bones, weights and clips on every LOD. Only the eye and eyelid bones may differ (flatter lids),
and triangles may be added at the end (lidblend cov=1). usage: py lidblend_check.py <old.glb> <new.glb>"""
import sys, numpy as np
from glbskin import GlbRig
A, B = GlbRig(sys.argv[1]), GlbRig(sys.argv[2]); assert A.jnames == B.jnames and list(A.anims) == list(B.anims)
keep = [i for i, n in enumerate(A.jnames) if not n.startswith('eye')]; assert np.allclose(A.ibm[keep], B.ibm[keep])
for c in A.anims:
    for t in (0, .18, .4, 1.):
        x, y = A.world(c, t), B.world(c, t); assert all(np.allclose(x[A.joints[i]], y[B.joints[i]], atol=1e-5) for i in keep), (c, t)
for k, a in A.meshes.items():
    b = B.meshes[k]; n = len(a['F']); f = lambda m, X: X[m['F'][:n]]; assert len(b['F']) >= n and np.abs(f(a, a['P'])-f(b, b['P'])).max() < 1e-6 and (f(a, a['J']) == f(b, b['J'])).all() and np.abs(f(a, a['W'])-f(b, b['W'])).max() < 1e-4, k
print('same body', sys.argv[2], {k[-5:]: (len(m['F']), len(m['F'])-len(A.meshes[k]['F'])) for k, m in B.meshes.items()})
