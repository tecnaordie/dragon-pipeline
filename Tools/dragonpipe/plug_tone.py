"""After wing_plug.py: the covers get the tone of the membrane around them and a finer grain, and where the upper and lower cover cross each other the visible back gets a face of its own.
usage: py plug_tone.py <in.glb> <out.glb>      covers = small wing shells of 400-1200 triangles"""
import sys, numpy as np
from scipy import ndimage as ndi
from gfix import *
from soft import View, raster, bilinear
from rigposes import skin
W = 2000


def main(src, dst):
    E = Edit(src); V = View(src); m = E.mesh[E.px]; X = V.bones('glide', .3) @ E.G.ibm; Q = skin(m, X); J = E.G.jnames; F = m['F'].copy(); fs = shells(weld(m['P']), F)[F[:, 0]]; n = np.bincount(fs); dn = E.dom(m); S = E.maps['basecolor'].shape[0]; mem = np.zeros(len(Q))
    np.add.at(mem, np.arange(len(Q)).repeat(4), (np.array([j.startswith('wing_membrane') for j in J])[m['J']]*m['W']).ravel()); plugs = [k for k in range(len(n)) if 400 < n[k] < 1200 and J[dn[F[fs == k][0, 0]]].startswith('wing')]; plug = np.isin(fs, plugs); assert plugs
    c = (Q.max(0)+Q.min(0))/2; k = W/(np.ptp(Q[:, 0])*1.04); H = int(np.ptp(Q[:, 2])*k*1.04); T = lambda s: np.stack([(Q[:, 0]-c[0])*k+W/2, (Q[:, 2]-c[2])*k+H/2, -s*Q[:, 1]], 1); extra = []
    for sd in (1, -1):
        _, I, bc, back = raster(T(sd), F, H, W, False); a = np.cross(Q[F[:, 1]]-Q[F[:, 0]], Q[F[:, 2]]-Q[F[:, 0]])[:, 1]*sd; f = np.where(I >= 0, I, 0); extra.append(np.unique(I[(I >= 0) & plug[f] & (a[f] < 0)])); ok = (I >= 0) & ~plug[f] & (a[f] > 0) & (mem[F[f]].mean(-1) > .3); ok = ndi.binary_erosion(ok, iterations=2); y, x = np.nonzero(ok); b = np.c_[1-bc[y, x].sum(1), bc[y, x]]; col = bilinear(E.maps['basecolor'], (m['uv'][F[I[y, x]]]*b[..., None]).sum(1))[:, :3]; t = T(sd)[:, :2]
        for s in plugs:
            if np.median(a[fs == s]) < 0: continue
            u = np.unique(F[fs == s]); d = np.linalg.norm(np.stack([x, y], 1)-t[u].mean(0), axis=1); r0 = np.percentile(np.linalg.norm(t[u]-t[u].mean(0), axis=1), 90); ring = (d > .7*r0) & (d < 1.7*r0); v = m['uv'][u]*S; lo, hi = np.floor(v.min(0)).astype(int)-4, np.ceil(v.max(0)).astype(int)+5; A = E.maps['basecolor'][lo[1]:hi[1], lo[0]:hi[0]]; im = A[..., :3].astype(float); g = ndi.gaussian_filter(im, (3, 3, 0)); shift = (np.median(col[ring], 0)-np.median(im.reshape(-1, 3), 0)) if ring.sum() > 50 else np.zeros(3); A[..., :3] = (g+(im-g)*.45+shift+np.random.default_rng(s).normal(0, 9, im.shape[:2]+(1,))).clip(0, 255); print('  cover', s, 'tone shift', shift.round(1).tolist(), int(ring.sum()))
    bad = np.unique(np.concatenate(extra)); f2 = F[bad][:, ::-1]; u, i = np.unique(f2, return_inverse=True); o = len(m['P'])
    for K in ('P', 'uv', 'J', 'W'): m[K] = np.r_[m[K], m[K][u]]
    m['N'] = np.r_[m['N'], -m['N'][u]]; m['F'] = np.r_[m['F'], i.reshape(-1, 3)+o]; E.save(dst); print(pathlib.Path(src).name, len(plugs), 'covers toned,', len(bad), 'back faces closed, triangles', len(m['F'])); assert len(m['F']) <= 80000


if __name__ == '__main__': main(*sys.argv[1:3])
