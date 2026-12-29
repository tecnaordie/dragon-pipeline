"""Checks the resting clips of finished GLBs from the file itself: paw slide while the paw is on the floor, lowest skin point, biggest joint speed, stretched edges, clip joins.
usage: py rest_check.py <game.glb> [...]"""
import os, sys, pathlib
os.environ.setdefault('DRAGONPIPE_SPECIES', 'dragon_j_adult')
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent/'dragonpipe'))
from glbskin import GlbRig
from rigposes import Poser, skin

for path in sys.argv[1:]:
    G = GlbRig(path); P = Poser(G); g0 = P.H[P.ix['root'], 1]; m = next(v for k, v in G.meshes.items() if k.endswith('LOD2')); size = float(np.ptp(m['P'], axis=0).max()); dom = np.array(P.n)[m['J'][np.arange(len(m['P'])), m['W'].argmax(1)]]; paw = {f: P.ix[f] for f in ('hand_L', 'hand_R', 'foot_L', 'foot_R')}
    F = m['F']; e = np.unique(np.sort(np.r_[F[:, :2], F[:, 1:], F[:, [0, 2]]], 1), axis=0); L = np.linalg.norm(m['P'][e[:, 0]]-m['P'][e[:, 1]], axis=1); torso = np.array([not n.startswith(('wing', 'tail')) for n in dom]); print(pathlib.Path(path).name)
    def stretched(q): l = np.linalg.norm(q[e[:, 0]]-q[e[:, 1]], axis=1); return int(((l > 3*L) & (l-L > .004*size)).sum())
    print('   for scale: stretched edges in idle', stretched(skin(m, P.clip('idle', 0) @ G.ibm)), 'sleep', stretched(skin(m, P.clip('sleep', 1) @ G.ibm)))
    for c in ('sit_down', 'sit', 'lie_down', 'lie', 'wake'):
        N = round(G.duration(c)*30); W = np.stack([P.clip(c, t/30) for t in range(N+1)]); slide = 0.
        for f, i in paw.items():
            q = W[:, i, :3, 3]; down = q[:, 1] < min(q[0, 1], q[-1, 1])+.0015*size; d = np.linalg.norm(np.diff(q[:, [0, 2]], axis=0), axis=1); slide = max(slide, float((d*(down[1:] & down[:-1])).sum())/size)
        V = np.linalg.norm(np.diff(W[:, :, :3, 3], axis=0), axis=2)/size; k = np.unravel_index(V.argmax(), V.shape); J = np.linalg.norm(np.diff(W[:, :, :3, 3], n=2, axis=0), axis=2)/size; j = np.unravel_index(J.argmax(), J.shape); Q = [skin(m, W[t] @ G.ibm) for t in range(0, N+1, 6)]; s = [stretched(q) for q in Q]
        print(f'   {c:9} slide {slide*100:.2f} % | lowest body {min(q[torso, 1].min()-g0 for q in Q)/size*100:+.1f} other {min(q[~torso, 1].min()-g0 for q in Q)/size*100:+.1f} % | fastest {V.max()*100:.1f} %/frame {P.n[k[1]]}@{k[0]} | biggest jolt {J.max()*100:.2f} % {P.n[j[1]]}@{j[0]} | stretched edges {max(s)}@{6*int(np.argmax(s))}', flush=True)
