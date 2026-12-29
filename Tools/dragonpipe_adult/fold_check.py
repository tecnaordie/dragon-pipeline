"""Old against new delivery of one adult after a clip-only wing change: every clip, every 2nd frame. Contact (wing edges into body / other wing), lowest wing point, biggest wing joint step per frame, stretched wing edges;
mesh, weights, textures, skeleton, clip lengths, flight clips and all other bones must be identical.   usage: py fold_check.py <old.glb> <new.glb>      exit 1 = something else changed"""
import os, sys, pathlib
os.environ.setdefault('DRAGONPIPE_SPECIES', 'dragon_j_adult')
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent), str(pathlib.Path(__file__).resolve().parent.parent/'dragonpipe')]
from fold_tight import *

R = [Poser(GlbRig(p)) for p in sys.argv[1:3]]; A, B = (r.G for r in R); bad = []; wing = np.array([n.startswith('wing_') for n in R[0].n]); print(pathlib.Path(sys.argv[2]).name)
if A.jnames != B.jnames or not np.array_equal(A.ibm, B.ibm) or list(A.anims) != list(B.anims): bad.append('skeleton or clip list')
for k, m in A.meshes.items():
    if any(not np.array_equal(m[q], B.meshes[k][q]) for q in 'PJWF'): bad.append('mesh '+k)
img = lambda G: [bytes(G.b[v.get('byteOffset', 0):v.get('byteOffset', 0)+v['byteLength']]) for v in (G.g['bufferViews'][i['bufferView']] for i in G.g['images'])]
if img(A) != img(B): bad.append('textures')
pt = wing_hits.parts(A); m, E, T, body = pt; outer = np.flatnonzero(np.isin(m['J'][np.arange(len(m['P'])), m['W'].argmax(1)], np.flatnonzero(wing))); e = np.concatenate(list(E.values())); L = np.linalg.norm(m['P'][e[:, 0]]-m['P'][e[:, 1]], axis=1); size = np.ptp(m['P'], axis=0).max(); g0 = R[0].H[R[0].ix['root'], 1]
for c in A.anims:
    if abs(A.duration(c)-B.duration(c)) > 1e-4: bad.append('length '+c)
    ts = np.arange(0, A.duration(c)+1e-6, 1/30); row = []
    for P in R:
        W = np.stack([P.clip(c, float(t)) for t in ts]); h = []; lo = 9; st = 0
        for M in W[::2]: V = np.ascontiguousarray(skin(m, M @ A.ibm)); h.append(wing_hits.touch(pt, M @ A.ibm, True)); lo = min(lo, V[outer, 1].min()-g0); l = np.linalg.norm(V[e[:, 0]]-V[e[:, 1]], axis=1); st = max(st, int(((l > 3*L) & (l-L > .004*size)).sum()))
        h = np.array(h); row.append((W, f'body {h[:, 0].max():3d}@{2*h[:, 0].argmax():<3d} mean {h[:, 0].mean():5.1f} wing {h[:, 1].max():3d}@{2*h[:, 1].argmax():<3d} low {lo/size*100:+5.1f} % step {np.linalg.norm(np.diff(W[:, :, :3, 3][:, wing], axis=0), axis=2).max()/size*100 if len(W) > 1 else 0:4.1f} % stretched {st}'))
    (Wa, a), (Wb, b) = row; d = np.abs(Wa-Wb).max((0, 2, 3))
    if d[~wing].max() > 2e-4: bad.append(f'other bones in {c} ({R[0].n[np.where(wing, 0, d).argmax()]} {d[~wing].max():.4f})')
    if c in FLIGHT and d.max() > 2e-4: bad.append('flight clip '+c)
    if d.max() > 2e-4: print(f'  {c:14} was {a}\n  {"":14} now {b}', flush=True)
print('  CHANGED ELSEWHERE: '+', '.join(bad) if bad else '  everything else identical'); sys.exit(bool(bad))
