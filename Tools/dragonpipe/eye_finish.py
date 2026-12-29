"""Clean eye openings after seal.py. Only the Proxy is edited: run lod_rebuild.py afterwards.
usage: py eye_finish.py <in.glb> <out.glb> [smooth=0] [scaleL=1] [scaleR=1] [skin=0] [cross=0] [fill=0] [reach=1.75] [corner=y,z,y,z]
  smooth = passes over the ragged edge between skin and the skirt that runs to the eyeball
  scale  = eyeball and lids grow about the eye centre (small eye in a wide socket)
  skin   = 1: flat-coloured and near-black faces of the socket take real skin texels from the nearest skin triangle
  cross  = 1: parts of the left eye and lids that reach into the right socket through a narrow head are removed, and the reverse
  fill   = 1: open skin edges around the eye that got no skirt are closed down to the eyeball, up to reach eye radii away (keep it small where the mouth lining is near)
  corner = skin patch under a ragged outer eye corner"""
import os, sys
os.environ.setdefault('DRAGONPIPE_SPECIES', 'dragon_j_adult')
import numpy as np
from gfix import *
from mouth_close import split
from seal import skirt
from tooth_clean import texcol


def main(src, dst, smooth=0, scaleL=1, scaleR=1, skin=0, cross=0, fill=0, reach=1.75, corner=None):
    E = Edit(src); m = E.mesh[E.px]; S = len(E.maps['basecolor']); nm = E.G.jnames
    for q, sg in (('L', 1), ('R', -1)):
        ids = [i for i, n in enumerate(nm) if n in (f'eye_{q}', f'eyelid_upper_{q}', f'eyelid_lower_{q}')]
        if cross: k = (np.isin(E.dom(m), ids) & (m['P'][:, 0]*sg < -.004*E.size))[m['F']].all(1); E.drop(m, k); print(q, 'faces past the middle', k.sum())
        c, r = ball(E, m, q); scale = scaleL if q == 'L' else scaleR
        if scale != 1: k = np.isin(E.dom(m), ids); m['P'][k] = c+(m['P'][k]-c)*scale; r *= scale; print(q, 'radius', r)
        d = np.linalg.norm(m['P']-c, axis=1)/r; own = np.isin(E.dom(m), [i for i, n in enumerate(nm) if n.startswith('eye')]); F = m['F']
        if skin:
            U = m['uv'][F]; c_ = texcol(E, m, F); med = np.median(c_, 1); flat = ((np.ptp(U, axis=1).max(1) < 1e-6) | (med.max(1) < 48) & (np.ptp(U, axis=1).max(1)*S > 3)) & (d[F] < 2.2).all(1) & ~own[F].any(1); area = np.abs((U[:, 1, 0]-U[:, 0, 0])*(U[:, 2, 1]-U[:, 0, 1])-(U[:, 1, 1]-U[:, 0, 1])*(U[:, 2, 0]-U[:, 0, 0]))*S*S
            ref = np.median(med[(d[F] < 1.9).all(1) & (d[F] > 1.2).all(1) & ~own[F].any(1)], 0); good = np.flatnonzero((area > 60) & (np.abs(med-ref).max(1) < 60) & (np.abs(med[:, 2]/(med[:, 0]+1)-ref[2]/ref[0]) < .1) & (c_.min((1, 2)) > 8) & (d[F] < 3).all(1) & (d[F] > 1.25).all(1) & ~own[F].any(1)); C = m['P'][F].mean(1); f = np.flatnonzero(flat); g = good[[np.linalg.norm(C[good]-C[i], axis=1).argmin() for i in f]]; u = U[g]; split(m, f, u.mean(1, keepdims=True)+.7*(u-u.mean(1, keepdims=True))); print(q, 'filler faces with skin', len(f)); d = np.linalg.norm(m['P']-c, axis=1)/r; own = np.isin(E.dom(m), [i for i, n in enumerate(nm) if n.startswith('eye')]); F = m['F']
        if smooth:
            w = weld(m['P']); n = w.max()+1; near = (d[F] < 1.6).all(1) & ~own[F].any(1); sk = near & (d[F] < .985).any(1); inner = np.zeros(n, bool); inner[w[F[sk]].ravel()] = True; outer = np.zeros(n, bool); outer[w[F[near & ~sk]].ravel()] = True; dn = np.zeros(n); dn[w] = d; rim = inner & outer & (dn > .99)
            e = np.unique(np.sort(np.r_[w[F[sk]][:, :2], w[F[sk]][:, 1:], w[F[sk]][:, [2, 0]]], 1), axis=0); e = e[rim[e].all(1)]; a = np.r_[e[:, 0], e[:, 1]]; b = np.r_[e[:, 1], e[:, 0]]; g = np.bincount(a, minlength=n); X = np.zeros((n, 3)); X[w] = m['P']; X0 = X.copy(); u = np.flatnonzero(rim & (g > 1))
            for _ in range(int(smooth)): Y = np.zeros((n, 3)); np.add.at(Y, a, X[b]); X[u] = .5*X[u]+.5*Y[u]/g[u, None]
            v = X[u]-c; l = np.linalg.norm(v, axis=1); X[u] = c+v*(np.maximum(l, 1.025*r)/l)[:, None]; k = np.isin(w, u); m['P'][k] = X[w[k]]; print(q, 'rim vertices', len(u), 'largest move %', (np.linalg.norm(X-X0, axis=1).max()/E.size*100).round(3))
        if fill:
            F = m['F']; w = weld(m['P']); d = np.linalg.norm(m['P']-c, axis=1)/r; own = np.isin(E.dom(m), [i for i, n in enumerate(nm) if n.startswith('eye')]); F = F[~own[F].any(1)]; e = open_edges(w, F); e = e[((d[e] > 1) & (d[e] < reach)).all(1)]
            sk = F[(d[F] < .985).any(1) & (d[F] > .9).all(1)]; v = np.unique(sk); uv0, uv1 = np.median(m['uv'][v[d[v] > 1.03]], 0), np.median(m['uv'][v[d[v] < .985]], 0); T = c+(m['P'][e]-c)/d[e][..., None]*.975; J = np.zeros((len(e), 2, 4), int); J[..., 0] = E.ix['head']; W = np.zeros((len(e), 2, 4)); W[..., 0] = 1
            if len(e): skirt(E, m, e, T, J, W, uv0, uv1, True)
            print(q, 'open rim edges closed', len(e))
        if corner:                                                                 # two rest-pose points (y, z from the eye centre, in eye radii) on the outer rim, above and below the notch
            a, b = np.array(corner).reshape(2, 2); t = np.linspace(-.15, 1.15, 14)[:, None]; yz = (a*(1-t)+b*t)*r; rows = []
            for off, rad in ((0, .975), (0, 1.035), (-.12, 1.05), (-.24, 1.05)): v = np.c_[np.zeros(len(yz)), yz[:, 0], yz[:, 1]+off*r]; v[:, 0] = sg*np.sqrt(np.maximum((rad*r)**2-(v[:, 1:]**2).sum(1), 0)); rows.append(c+v)
            n = len(t); med = np.median(texcol(E, m, m['F']), 1); C = m['P'][m['F']].mean(1); own = np.isin(E.dom(m), [i for i, n_ in enumerate(nm) if n_.startswith('eye')]); lum = med.sum(1); near = (np.linalg.norm(C-rows[3][n//2], axis=1) < .5*r) & ~own[m['F']].any(1); g = np.flatnonzero(near)[np.argmin(np.abs(lum[near]-np.median(lum[near])))]; u = m['uv'][m['F'][g]].mean(0); dark = m['uv'][m['F'][np.flatnonzero(near)[np.argmin(lum[near])]]].mean(0)
            i = (np.arange(3)[:, None]*n+np.arange(n-1)).ravel(); F = np.r_[np.c_[i, i+1, i+n+1], np.c_[i, i+n+1, i+n]]; J = np.zeros((4*n, 4), int); J[:, 0] = E.ix['head']; E.add(m, np.concatenate(rows), np.r_[np.tile(dark, (n, 1)), np.tile(u, (3*n, 1))], J, np.tile([1., 0, 0, 0], (4*n, 1)), F, True)
    E.save(dst)


if __name__ == '__main__': main(sys.argv[1], sys.argv[2], **{k: [float(x) for x in v.split(',')] if ',' in v else float(v) for k, v in (a.split('=') for a in sys.argv[3:])})
