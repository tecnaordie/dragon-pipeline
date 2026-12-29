"""Hide holes that go through a wing membrane. The older flat plate between the skins (wing_patch.py) is removed; then the upper and the lower skin each
get their own cover: a surface fitted to the clean membrane around the hole (height, weights, normals, colour), a hair above the rounded rim, and further out it
follows the real skin from just below. No clean edge loop is needed (these meshes are not manifold there). Proxy only: run lod_rebuild.py after it.
usage: py wing_plug.py <in.glb> <reference with open holes.glb> <out.glb> [area=6e-5] [rim=.006] [reach=.013]      rim, reach in body sizes"""
import sys, numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import RBFInterpolator
from gfix import *
from soft import View, raster, bilinear
from rigposes import skin
from wing_patch import holes
W = 2400


def main(src, ref, dst, area='6e-5', rim='.006', reach='.013'):
    E = Edit(src); V = View(ref); X = V.bones('glide', 0.) @ V.G.ibm; J = E.G.jnames; isw = np.array([n.startswith('wing') for n in J]); mem = np.array([n.startswith('wing_membrane') for n in J]); nj = len(J); S = E.maps['basecolor'].shape[0]; m = E.mesh[E.px]
    Q = skin(V.m, X); c = (Q.max(0)+Q.min(0))/2; k = W/(np.ptp(Q[:, 0])*1.04); H = int(np.ptp(Q[:, 2])*k*1.04); T = lambda q, s: np.stack([(q[:, 0]-c[0])*k+W/2, (q[:, 2]-c[2])*k+H/2, -s*q[:, 1]], 1); px = E.size*k; r1, r2 = int(np.ceil(float(rim)*px)), int(np.ceil(float(reach)*px))
    hs = holes(raster(T(Q, 1), V.m['F'], H, W, False)[1], isw[V.m['J'][np.arange(len(Q)), V.m['W'].argmax(1)]][V.m['F']].all(1), float(area)*px**2); assert hs, 'reference has no open holes'; g = np.any(hs, 0); g = ndi.binary_dilation(g, iterations=r1)
    s = shells(weld(m['P']), m['F']); fs = s[m['F'][:, 0]]; n = np.bincount(fs, minlength=s.max()+1); q = T(skin(m, X), 1); C = q[m['F']].mean(1)[:, :2].round().astype(int); on = g[C[:, 1].clip(0, H-1), C[:, 0].clip(0, W-1)] & isw[E.dom(m)[m['F'][:, 0]]]; full = np.bincount(fs[on], minlength=len(n)) > .9*n; plate = (full & (n > 0) & (n < 3000))[fs]; print('holes', len(hs), 'old plate triangles removed', int(plate.sum())); E.drop(m, plate)
    F0, uv0, q = m['F'].copy(), m['uv'].copy(), skin(m, X); D = np.zeros((len(q), nj)); np.add.at(D, (np.repeat(np.arange(len(q)), 4), m['J'].ravel()), m['W'].ravel()); share = D[:, mem].sum(1); N0 = m['N'].copy()
    for sd in (1, -1):
        _, I, bc, back = raster(T(q, sd), F0, H, W, False)
        for h in hs:
            dom = ndi.binary_dilation(h, iterations=r2); ring = ndi.binary_dilation(h, iterations=r1+2*r2) & ~ndi.binary_dilation(h, iterations=r1) & (I >= 0); y, x = np.nonzero(ring); f = F0[I[y, x]]; b = np.c_[1-bc[y, x].sum(1), bc[y, x]]; at = lambda v: (v[f]*b[..., None]).sum(1); sv = at(share[:, None])[:, 0]; thr = .95*np.median(sv); ok = sv > thr; hy = at(q)[:, 1]
            z = np.flatnonzero(ok); A = np.c_[x, y, np.ones(len(x))]; A = np.c_[A, (x-x.mean())**2/99, (y-y.mean())**2/99, (x-x.mean())*(y-y.mean())/99]
            for _ in range(4): e = hy-A @ np.linalg.lstsq(A[z], hy[z], rcond=None)[0]; e = e-np.median(e[z]); z = np.flatnonzero(ok & (np.abs(e) < max(2.5*np.median(np.abs(e[z])), .0008*E.size)))          # ribs stand out of the skin: leave them out
            z = z[np.random.default_rng(0).permutation(len(z))[:420]]; st = 4; yy, xx = np.nonzero(ndi.binary_dilation(dom, iterations=st)); yy, xx = np.unique(yy//st)*st, np.unique(xx//st)*st; gx, gy = np.meshgrid(np.arange(xx[0], xx[-1]+st, st), np.arange(yy[0], yy[-1]+st, st)); keep = dom[gy.clip(0, H-1), gx.clip(0, W-1)]; sh = keep.shape; I2 = np.c_[gx.ravel(), gy.ravel()].astype(float)
            fit = lambda val, sm: RBFInterpolator(np.c_[x, y][z].astype(float), val[z], kernel='thin_plate_spline', smoothing=sm)(I2); gi = (gy.clip(0, H-1).ravel(), gx.clip(0, W-1).ravel()); far = ndi.distance_transform_edt(~h)[gi]/r1; f2 = F0[np.maximum(I[gi], 0)]; b2_ = np.c_[1-bc[gi].sum(1), bc[gi]]; skin_h = (q[f2, 1]*b2_).sum(1); fh = fit(hy[:, None], 50.)[:, 0]; u_ = np.clip((1.7-far)/.8, 0, 1); u_ = np.where(I[gi] >= 0, u_*u_*(3-2*u_), 1.); hgt = u_*(fh+sd*.0006*E.size)+(1-u_)*(skin_h-sd*.0008*E.size)          # over the hole and its rounded rim: the fitted surface; further out: just under the real skin, ribs included
            DD = np.maximum(RBFInterpolator(np.c_[x, y][z].astype(float), at(D)[z], kernel='linear', smoothing=5.)(I2), 0); DD = u_[:, None]*DD/DD.sum(1, keepdims=True)+(1-u_[:, None])*(D[f2]*b2_[..., None]).sum(1); world = np.c_[(I2[:, 0]-W/2)/k+c[0], hgt, (I2[:, 1]-H/2)/k+c[2]]
            o = np.argsort(-DD, 1)[:, :4]; ww = np.take_along_axis(DD, o, 1); ww /= ww.sum(1, keepdims=True); Mx = (ww[:, :, None, None]*X[o]).sum(1); Pb = np.array([np.linalg.solve(M[:3, :3], v-M[:3, 3]) for M, v in zip(Mx, world)]); Nn = RBFInterpolator(np.c_[x, y][z].astype(float), at(N0)[z], kernel='linear', smoothing=20.)(I2); Nn /= np.linalg.norm(Nn, axis=1)[:, None]
            i = np.arange(len(I2)).reshape(sh); a, b2, c2, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(); u = (keep[:-1, :-1] | keep[:-1, 1:] | keep[1:, :-1] | keep[1:, 1:]).ravel(); tr = np.r_[np.c_[a, c2, b2][u], np.c_[b2, c2, d][u]]; tr = tr if sd > 0 else tr[:, ::-1]
            big = max(np.ptp(I2, axis=0))+2*st; o0 = I2.min(0)-st; t3 = T(q, 1)[:, :2]; fr = F0[np.unique(I[y, x][ok])]; ar = lambda v: np.abs((v[fr[:, 1], 0]-v[fr[:, 0], 0])*(v[fr[:, 2], 1]-v[fr[:, 0], 1])-(v[fr[:, 1], 1]-v[fr[:, 0], 1])*(v[fr[:, 2], 0]-v[fr[:, 0], 0])).sum(); B = int(np.clip(big*np.sqrt(ar(uv0)/ar(t3))*S, 48, 256)); sc = B/big; w = 3*B                                                # block B x B at the texel density of the skin, with its surroundings for the colour
            org = o0-B/sc; _, I3, b3, _ = raster(np.c_[(t3-org)*sc, -sd*q[:, 1]*sc], F0, w, w, False); gy2, gx2 = np.mgrid[:w, :w]; pq = np.stack([gx2, gy2], -1)/sc+org; pi = pq.round().astype(int); hole = ndi.binary_dilation(h, iterations=r1)[pi[..., 1].clip(0, H-1), pi[..., 0].clip(0, W-1)]; other = g[pi[..., 1].clip(0, H-1), pi[..., 0].clip(0, W-1)]; hit = (I3 >= 0) & ~other & (np.where(I3 >= 0, share[F0[np.maximum(I3, 0), 0]], 0) > thr); vy, vx = np.nonzero(hit); uvp = (uv0[F0[I3[vy, vx]]]*np.c_[1-b3[vy, vx].sum(1), b3[vy, vx]][..., None]).sum(1); block = {}
            for K in E.maps:
                if K == 'normal': block[K] = np.tile(np.array([128, 128, 255], np.uint8), (B, B, 1)); continue
                im = np.zeros((w, w, 3)); im[vy, vx] = bilinear(E.maps[K], uvp)[:, :3]; G = lambda v, sg: ndi.gaussian_filter(v, (sg, sg, 0)); wt = hit[..., None].astype(float); fill = G(im*wt, B/8)/np.maximum(G(wt, B/8), 1e-9); far = G(wt, B/8)[..., 0] < 1e-3; fill[far] = np.median(im[vy, vx], axis=0)                                                          # broad tone from around, fine grain as noise of the same strength
                fine = G(im*wt, 2)/np.maximum(G(wt, 2), 1e-9); hi = (im-fine)[vy, vx]; near = np.linalg.norm(np.c_[vy, vx]-1.5*B, axis=1) < 1.2*B; sg = np.median(np.abs(hi[near]), axis=0)*1.2 if near.any() else 0.; no_ = G(np.random.default_rng(1).normal(size=(w, w, 1)), .9); fill = fill+no_/no_.std()*sg
                soft = np.clip(ndi.gaussian_filter((~hit).astype(float), 1.5)*2, 0, 1)[..., None]; block[K] = (im*(1-soft)+fill*soft)[B:2*B, B:2*B].clip(0, 255).astype(np.uint8)
            by, bx = E.free(B+8, B+8); no = len(m['P'])
            for K, v in block.items(): E.maps[K][by:by+B+8, bx:bx+B+8] = np.pad(v, ((4, 4), (4, 4), (0, 0)), 'edge')
            used, tr = np.unique(tr, return_inverse=True); tr = tr.reshape(-1, 3); m['P'] = np.r_[m['P'], Pb[used]]; m['N'] = np.r_[m['N'], Nn[used]]; m['uv'] = np.r_[m['uv'], ((I2-o0)*sc+(bx+4, by+4))[used]/S]; m['J'] = np.r_[m['J'], o[used]]; m['W'] = np.r_[m['W'], ww[used]]; m['F'] = np.r_[m['F'], tr+no]; print('  side', sd, 'at', np.argwhere(h).mean(0).round().tolist(), 'triangles', len(tr), 'texture', B, 'fit mm', round(float(np.abs(hy[z]-A[z] @ np.linalg.lstsq(A[z], hy[z], rcond=None)[0]).mean()*1000), 1))
    E.save(dst)


if __name__ == '__main__': main(*[a for a in sys.argv[1:] if '=' not in a], **dict(a.split('=') for a in sys.argv[1:] if '=' in a))
