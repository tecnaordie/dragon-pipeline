"""Remakes the second half of eat_headshake: the side-to-side shake looked like "I do not like this". The bites stay; then three chews, a swallow with a small lift of the head,
half-closed happy eyes, one nod and a wagging tail. Clip name kept, length 3.1 s (was 2.5). Works on any finished game GLB, adult or hatchling.
usage: py eat_happy.py <in.glb> <out.glb>"""
import os, sys, pathlib
os.environ.setdefault('DRAGONPIPE_SPECIES', 'dragon_j_adult')
import numpy as np
from scipy.spatial.transform import Rotation as Q
from glbskin import GlbRig
from rigposes import Poser, rot, X, Y, Z
from mh_common import read, write, add_acc
from more_clips import kf, bump, part
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]/'dragonpipe_adult'))
from adult_eyes import compact
T, FPS, NAME = 3.1, 30, 'eat_headshake'


def main(src, dst):
    G = GlbRig(src); P = Poser(G); ix, par = P.ix, np.array(P.par); up = np.maximum(par, 0); D = G.duration(NAME); loc = lambda W: np.where((par >= 0)[:, None, None], np.linalg.inv(W[up]) @ W, W); E0 = loc(P.clip(NAME, D)); E0w = P.clip(NAME, D)
    B = [loc(P.clip('blink', t)) for t in np.linspace(0, G.duration('blink'), 25)]; lids = [i for n, i in ix.items() if n.startswith('eyelid')]; amp = [sum(np.trace(b[i, :3, :3].T @ E0[i, :3, :3]) for i in lids) for b in B]; shut = B[int(np.argmin(amp))]
    neck, tail = [sorted(n for n in ix if n.startswith(p) and n[-1].isdigit()) for p in ('neck_', 'tail_')]; n = len(par); ts = np.arange(round(T*FPS)+1)/FPS; out = []
    order = sorted(range(n), key=lambda i: (0 if par[i] < 0 else 1)); depth = lambda i: 0 if par[i] < 0 else 1+depth(par[i]); order = sorted(range(n), key=depth)
    for t in ts:
        w = np.clip((t-1.16)/.46, 0, 1); w = w*w*(3-2*w); A = loc(P.clip(NAME, min(t*1.12, .6*D))); L = A.copy()
        if w > 0: L[:, :3, 3] = A[:, :3, 3]*(1-w)+E0[:, :3, 3]*w; L[:, :3, :3] = [a @ part(a.T @ e, w) for a, e in zip(A[:, :3, :3], E0[:, :3, :3])]
        lift = lambda q: kf(q, (1.95, 0), (2.08, .35), (2.24, -1), (2.38, -.85), (2.56, .95), (2.74, -.12), (2.92, 0)); chew = lambda q: np.sin(2*np.pi*3.4*(q-1.42))*bump(q, 1.38, 2.08) if 1.38 < q < 2.08 else 0.; env = kf(t, (1.25, 0), (1.6, .8), (2.4, 1), (2.75, .75), (T, 0)); add = {}
        for k, b in enumerate(neck): add[b] = rot(X, 1.9*lift(t-.012*(len(neck)-k))+.35*chew(t-.05))                                             # head leads, the neck base follows
        add['head'] = rot(Z, 2.2*np.sin(2*np.pi*1.7*(t-1.42))*bump(t, 1.35, 2.15)) @ rot(X, 7*lift(t)+1.3*chew(t)) if 1.3 < t < T else np.eye(3)
        jaw = max(0., 8.5*(.5-.5*np.cos(2*np.pi*3.4*(t-1.42)))*bump(t, 1.36, 2.12)) if 1.36 < t < 2.12 else 0.; add['jaw'] = rot(Y, 2.2*np.sin(2*np.pi*3.4*(t-1.42)-.8)*(jaw > 0)*bump(t, 1.4, 2.06)) @ rot(X, jaw-2.5*bump(t, 2.08, 2.5))
        for k, b in enumerate(tail): q = t-.012*k; add[b] = rot(Y, (.35+1.15*(k+1)/len(tail))*40/len(tail)*np.sin(2*np.pi*1.75*(q-1.2))*env*kf(q, (1.2, 0), (1.45, 1), (9, 1)))
        W = L.copy()
        for i in order:
            if par[i] >= 0: W[i] = W[par[i]] @ L[i]
            a = add.get(P.n[i])
            if a is not None: W[i, :3, :3] = a @ W[i, :3, :3]
        L = loc(W); h0 = .55*kf(t, (1.55, 0), (1.85, 1), (2.7, 1), (2.98, 0))
        for i in lids: h = np.clip((.25 if "lower" in P.n[i] else .95)*h0+.95*bump(t, 2.02, 2.42), 0, 1); L[i, :3, :3] = L[i, :3, :3] @ part(L[i, :3, :3].T @ shut[i, :3, :3], h); L[i, :3, 3] = L[i, :3, 3]*(1-h)+shut[i, :3, 3]*h
        out.append(L)
    out = np.array(out); assert np.abs(out[0]-loc(P.clip(NAME, 0))).max() < 1e-3 and np.abs(out[-1]-E0).max() < 2e-3; g, b = read(src); b = bytearray(b); an = next(a for a in g['animations'] if a['name'] == NAME); had = {(c['target']['node'], c['target']['path']) for c in an['channels']}; old = {(c['target']['node'], c['target']['path']): c for c in an['channels']}; tin = add_acc(g, b, ts.astype(np.float32)[:, None], 5126, 'SCALAR', True); an['samplers'], keep = [], []
    for i, j in enumerate(G.joints):
        q = Q.from_matrix(out[:, i, :3, :3]).as_quat()
        for f in range(1, len(q)): q[f] *= -1 if q[f] @ q[f-1] < 0 else 1
        base = np.linalg.inv(P.rest[par[i]]) @ P.rest[i] if par[i] >= 0 else P.rest[i]
        for path, v, need in (('rotation', q, True), ('translation', out[:, i, :3, 3], (j, 'translation') in had or np.abs(out[:, i, :3, 3]-out[0, i, :3, 3]).max() > 1e-5)):
            if need: an['samplers'].append(dict(input=tin, output=add_acc(g, b, v.astype(np.float32), 5126, 'VEC4' if path == 'rotation' else 'VEC3'), interpolation='LINEAR')); keep.append(dict(sampler=len(an['samplers'])-1, target=dict(node=j, path=path)))
    an['channels'] = keep; write(dst, g, compact(g, b, {})); R = Poser(GlbRig(dst)); hx = np.array([R.clip(NAME, t)[ix['head'], :3, 3]-E0w[ix['head'], :3, 3] for t in ts[45:]]); s = R.H[:, 1].max()-R.H[:, 1].min(); assert np.abs(hx[:, 0]).max() < .03*s, 'head goes sideways'; print(pathlib.Path(src).name, 'eat clip', round(D, 2), 'to', T, 's, head sideways', round(float(np.abs(hx[:, 0]).max()/s), 4))


if __name__ == '__main__': main(*sys.argv[1:3])
