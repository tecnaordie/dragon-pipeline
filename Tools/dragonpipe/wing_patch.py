"""Close holes that go right through a wing membrane (double layer, so there is no open edge to fill): holes are found in the top view of the glide
pose, each gets a two-sided patch between the two layers with weights blended from its rim. All LODs.
usage: py wing_patch.py <in.glb> <out.glb> [min hole area in size^2]"""
import sys, numpy as np, cv2
from scipy import ndimage as ndi
from scipy.spatial import Delaunay
from gfix import *
from soft import View, raster
from rigposes import skin


def holes(I, wing, minpx):
    l, n = ndi.label(I < 0); edge = set(np.r_[l[0], l[-1], l[:, 0], l[:, -1]].tolist()); out = []
    for k in range(1, n+1):
        h = l == k
        if k in edge or h.sum() < minpx: continue
        rim = ndi.binary_dilation(h, iterations=2) & ~h; f = I[rim]; f = f[f >= 0]
        if len(f) and wing[f].mean() > .95: out.append(h)
    return out


def main(src, dst, area=6e-5):
    E = Edit(src); V = View(src); M = V.bones('glide', 0.); X = M @ V.G.ibm; S = E.maps['basecolor'].shape[0]; B = 64; W = 1800; nj = len(E.G.jnames); isw = np.array([n.startswith('wing') for n in E.G.jnames]); mem = np.array([n.startswith('wing_membrane') for n in E.G.jnames]); by, bx = E.free(B+8, B+8); done = False
    for n, m in E.mesh.items():
        Q = skin(m, X); k = W/(np.ptp(Q[:, 0])*1.04); c = (Q.max(0)+Q.min(0))/2; H = int(np.ptp(Q[:, 2])*k*1.04); T = lambda s: np.stack([(Q[:, 0]-c[0])*k+W/2, (Q[:, 2]-c[2])*k+H/2, -s*Q[:, 1]], 1); F = m['F']; wing = isw[E.dom(m)][F].all(1); a, b = raster(T(1), F, H, W, False), raster(T(-1), F, H, W, False); hs = holes(a[1], wing, float(area)*(E.size*k)**2)
        for h in hs:
            r = max(3, int(.006*E.size*k)); hh = np.pad(h, 1); g = ndi.binary_dilation(h, iterations=r) ; cn = max(cv2.findContours(g.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0]; cn = cn[np.linspace(0, len(cn), 29)[:-1].astype(int)]; ok = a[1][cn[:, 1], cn[:, 0]] >= 0; cn = cn[ok]; P, D = [], []
            for x, y in cn:
                f = a[1][y, x]; v, w = a[2][y, x]; bc = np.array([1-v-w, v, w]); d = np.zeros(nj)
                for i in range(3): np.add.at(d, m['J'][F[f, i]], bc[i]*m['W'][F[f, i]])
                P.append([(x-W/2)/k+c[0], (a[0][y, x]*-1+b[0][y, x])/2, (y-H/2)/k+c[2]]); D.append(d)
            P, D = np.array(P), np.array(D); st = max(4, int(np.sqrt(g.sum())/5)); yy, xx = np.nonzero(ndi.binary_erosion(g, iterations=st//2)); q = (yy % st == 0) & (xx % st == 0); C2 = np.c_[xx[q], yy[q]].astype(float); wt = 1/(((C2[:, None]-cn[None])**2).sum(2)+1)**1.5; wt /= wt.sum(1, keepdims=True); PP = np.r_[P, np.c_[(C2[:, 0]-W/2)/k+c[0], wt @ P[:, 1], (C2[:, 1]-H/2)/k+c[2]]]; DD = np.r_[D, wt @ D]; A2 = np.r_[cn, C2]
            t = Delaunay(A2).simplices; mid = A2[t].mean(1).round().astype(int); t = t[g[mid[:, 1], mid[:, 0]]]; o = np.argsort(-DD, 1)[:, :4]; ww = np.take_along_axis(DD, o, 1); ww /= ww.sum(1, keepdims=True); Mx = (ww[:, :, None, None]*X[o]).sum(1); Pb = np.stack([np.linalg.solve(Mx[i, :3, :3], PP[i]-Mx[i, :3, 3]) for i in range(len(PP))])
            if not done:                                                           # membrane texture sample next to the hole, copied to a free atlas block
                O = E.occupancy(0)*1; best = None; I0 = np.pad(np.cumsum(np.cumsum(O.astype(np.int64), 0), 1), ((1, 0), (1, 0))); vm = np.flatnonzero(mem[E.dom(m)]); u = (m['uv'][vm]*S).astype(int); u = u[((u > B) & (u < S-B)).all(1)]; full = np.array([I0[y+B//2, x+B//2]-I0[y-B//2, x+B//2]-I0[y+B//2, x-B//2]+I0[y-B//2, x-B//2] for x, y in u]) == B*B; cr = E.maps['basecolor']; cand = u[full] if full.any() else u; tone = np.array([cr[y-B//2:y+B//2, x-B//2:x+B//2].mean() for x, y in cand[:400]]); x, y = cand[:400][np.abs(tone-np.median(cr[(m['uv'][vm][:, 1]*S).astype(int) % S, (m['uv'][vm][:, 0]*S).astype(int) % S].mean(1))).argmin()]
                for K in E.maps: E.maps[K][by:by+B+8, bx:bx+B+8] = E.maps[K][y-B//2-4:y+B//2+4, x-B//2-4:x+B//2+4]
                done = True
            lo, sp = A2.min(0), np.ptp(A2, axis=0).max(); uv = (np.array([bx+4, by+4])+(A2-lo)/sp*B)/S; e1 = Pb[t[:, 1]]-Pb[t[:, 0]]; E.add(m, Pb, uv, o, ww, t, True)
        print(n, 'patched', len(hs))
    E.save(dst)


if __name__ == '__main__': main(*sys.argv[1:])
