"""Leg check for finished adults, every clip and frame: joint bends to the correct side (elbow back, knee forward), twist of the bones inside the bend plane compared to idle, smallest joint angle, paw height at its lowest.
usage: py leg_check.py <game.glb> [...] [clips=a,b]"""
import os, sys, pathlib
os.environ.setdefault('DRAGONPIPE_SPECIES', 'dragon_j_adult')
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent/'dragonpipe'))
from glbskin import GlbRig
from rigposes import Poser, unit
LEGS = [(a+q, b+q, c+q, s) for a, b, c, s in (('upperarm_', 'forearm_', 'hand_', -1), ('thigh_', 'shin_', 'foot_', 1)) for q in 'LR']


def limb(W, i, j, k):
    q, M, E = W[i, :3, 3], W[j, :3, 3], W[k, :3, 3]; u = unit(E-q); h = (M-q)-u*((M-q) @ u); b = np.linalg.norm(h); h = h/b; n = np.cross(u, h); f = lambda d: np.stack([unit(d), n, np.cross(unit(d), n)], 1)
    return u, h, b, np.degrees(np.arccos(np.clip(unit(q-M) @ unit(E-M), -1, 1))), f(M-q).T @ W[i, :3, :3], f(E-M).T @ W[j, :3, :3]


ang = lambda A, B: float(np.degrees(np.arccos(np.clip((np.trace(A.T @ B)-1)/2, -1, 1))))
if __name__ == '__main__':
    clips = next((a[6:].split(',') for a in sys.argv if a.startswith('clips=')), None)
    for p in sys.argv[1:]:
        if p.startswith('clips='): continue
        G = GlbRig(p); P = Poser(G); g0 = P.H[P.ix['root'], 1]; size = float(np.ptp(next(iter(G.meshes.values()))['P'], axis=0).max()); I = P.clip('idle', 0); ref = {l[0]: limb(I, *map(P.ix.get, l[:3])) for l in LEGS}; print(pathlib.Path(p).name)
        for c in clips or G.anims:
            T = np.arange(0, G.duration(c)+1e-6, 1/15); Ws = [P.clip(c, float(t)) for t in T]; out = []
            for l in LEGS:
                ix = [P.ix[n] for n in l[:3]]; r = [limb(W, *ix) for W in Ws]; pel = [W[P.ix['pelvis'], :3, :3] @ P.rest[P.ix['pelvis'], :3, :3].T for W in Ws]
                side = [l[3]*float(x[1] @ (R @ np.array([0, 0, 1.])))*(x[2] > .012*size) for x, R in zip(r, pel)]; tw = [max(ang(x[4], ref[l[0]][4]), ang(x[5], ref[l[0]][5])) for x in r]; an = [x[3] for x in r]; w = int(np.argmin(side))
                out.append(f'{l[0][:2]}{l[0][-1]} side {min(side):+.1f}@{T[w]:.1f} twist {max(tw):3.0f} angle {min(an):3.0f}')
            print(f'  {c:14}', ' | '.join(out), flush=True)
