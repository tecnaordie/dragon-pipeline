"""Run and walk: a leg that swings forward was folded so tightly (elbow and knee down to 20 degrees) that the skin of the joint came out as a spur. Every joint now keeps at least `lim` degrees:
the lifted paw simply stays a little further from the hip. Paws on the floor are not touched (their legs are never that bent).
usage: py gait_fix.py <in.glb> <out.glb> [lim=58]"""
import os, sys, pathlib
os.environ.setdefault('DRAGONPIPE_SPECIES', 'dragon_j_adult')
import numpy as np
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent.parent/'dragonpipe')]
from scipy.spatial.transform import Rotation as Q
from glbskin import GlbRig
from rigposes import Poser, unit
from mh_common import read, write, add_acc
from legs import LEGS, limb, fr


def main(src, dst, lim='58'):
    G = GlbRig(src); P = Poser(G); H, ix, par = P.H, P.ix, P.par; g, b = read(src); b = bytearray(b); lim = float(lim); rep = []
    for an in g['animations']:
        if an['name'] not in ('walk', 'run'): continue
        ch = {(q['target']['node'], q['target']['path']): q for q in an['channels']}; tin = an['samplers'][ch[G.joints[ix['thigh_L']], 'rotation']['sampler']]['input']; ts = G._cacc(tin).ravel(); M = np.stack([P.clip(an['name'], float(t)) for t in ts]); L = np.linalg.inv(M[:, np.maximum(par, 0)]) @ M; N = L.copy(); low = 180.; moved = 0.
        for a, e, c, sg in LEGS:
            i, j, k = ix[a], ix[e], ix[c]; l1, l2 = np.linalg.norm(H[j]-H[i]), np.linalg.norm(H[k]-H[j]); rm = np.sqrt(l1*l1+l2*l2-2*l1*l2*np.cos(np.radians(lim))); s = .18*rm
            for f, W in enumerate(M):
                q, E = W[i, :3, 3], W[k, :3, 3]; r = np.linalg.norm(E-q); low = min(low, np.degrees(np.arccos(np.clip((l1*l1+l2*l2-r*r)/(2*l1*l2), -1, 1))))
                x = r-rm
                if x > s: continue
                rn = rm if x < -s else rm+(x+s)**2/(4*s); u, h, A, B = limb(ix, W, a, e, c); d1 = (l1*l1-l2*l2+rn*rn)/(2*rn); J = q+u*d1+h*np.sqrt(max(0, l1*l1-d1*d1)); E2 = q+u*rn; n = np.cross(u, h); moved = max(moved, rn-r)
                Ri = fr(J-q, n) @ A; Rj = fr(E2-J, n) @ B; N[f, i, :3, :3] = W[par[i], :3, :3].T @ Ri; N[f, j, :3, :3] = Ri.T @ Rj; N[f, k, :3, :3] = Rj.T @ W[k, :3, :3]
        for i, j in enumerate(G.joints):
            if np.abs(N[:, i]-L[:, i]).max() < 1e-5: continue
            v = Q.from_matrix(N[:, i, :3, :3]).as_quat()
            for f in range(1, len(v)): v[f] *= -1 if v[f] @ v[f-1] < 0 else 1
            an['samplers'].append(dict(input=tin, output=add_acc(g, b, v.astype(np.float32), 5126, 'VEC4'), interpolation='LINEAR')); ch[j, 'rotation']['sampler'] = len(an['samplers'])-1
        rep.append(f"{an['name']}: smallest joint angle {low:.0f}, paw moved up to {moved:.3f}")
    write(dst, g, b); print(pathlib.Path(src).name, '|', '; '.join(rep)); R = Poser(GlbRig(dst)); W = R.clip('run', .2); assert np.isfinite(W).all()


if __name__ == '__main__': main(*sys.argv[1:3], **dict(a.split('=') for a in sys.argv[3:]))
