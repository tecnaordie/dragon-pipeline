"""Trace the sculpted smile crease (whole line, including the up-curled corners) on the hero geometry.
Concavity per vertex (umbrella Laplacian . normal) is splatted onto an orthographic front grid (front-most surface);
the crease is the cheapest path through the concave valley between the two corner dimples.
Output: WORK/mouth_crease.npz (x, y, z along the crease), qa/mouth_crease.png"""
import sys, numpy as np
from mh_common import *
import scipy.sparse as sp, scipy.sparse.csgraph as cg
from scipy import ndimage as nd
from PIL import Image, ImageDraw

p = np.load(WORK / 'p.npy').astype(np.float64); f = np.load(WORK / 'f.npy').astype(np.int64); wid = np.load(WORK / 'wid.npy')
DY = CFG['mouth'].get('crease_y_center', 0.065) - 0.065     # mouth height offset vs the Moon default
X0, X1, Y0, Y1, PX = -0.15, 0.15, 0.02 + DY, 0.16 + DY, 0.00025
box = (np.abs(p[:, 0]) < 0.17) & (p[:, 1] > 0.0 + DY) & (p[:, 1] < 0.18 + DY) & (p[:, 2] > CFG['mouth'].get('zmin', 0.74))
fm = box[f].all(1); F = wid[f[fm]]; NV = wid.max() + 1
Q = np.zeros((NV, 3)); Q[wid] = p
fn = np.cross(Q[F[:, 1]] - Q[F[:, 0]], Q[F[:, 2]] - Q[F[:, 0]]); N = np.zeros_like(Q)
for k in range(3): np.add.at(N, F[:, k], fn)
N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-20
e = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]; e = np.unique(np.sort(e, 1), axis=0)
A = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(NV, NV)).tocsr()
deg = np.asarray(A.sum(1)).ravel(); used = deg > 0
# multi-scale: average neighbourhood (3 rings) so the 1 mm scale texture bumps do not dominate
avg = Q.copy()
for _ in range(6): avg = np.where(used[:, None], (A @ avg) / np.maximum(deg, 1)[:, None], avg)
conc = ((avg - Q) * N).sum(1)            # > 0 : concave (valley)
# splat to the front grid, front-most surface only
W_ = int((X1 - X0) / PX); H_ = int((Y1 - Y0) / PX)
v = np.flatnonzero(used & (Q[:, 0] > X0) & (Q[:, 0] < X1) & (Q[:, 1] > Y0) & (Q[:, 1] < Y1) & (N[:, 2] > -0.3))
u_ = ((Q[v, 0] - X0) / PX).astype(int); w_ = ((Y1 - Q[v, 1]) / PX).astype(int)
o = np.argsort(Q[v, 2]); zb = np.full((H_, W_), -9.0); cimg = np.zeros((H_, W_)); idimg = np.full((H_, W_), -1)
for du in range(-2, 3):
    for dv in range(-2, 3):
        uu = np.clip(u_[o] + du, 0, W_ - 1); vv = np.clip(w_[o] + dv, 0, H_ - 1)
        cimg[vv, uu] = conc[v[o]]; zb[vv, uu] = Q[v[o], 2]; idimg[vv, uu] = v[o]
cimg = nd.gaussian_filter(cimg, 2)
cn = np.clip(cimg / np.percentile(cimg[cimg > 0], 99), 0, 1)
# shortest path through the valley: corner dimples are the strongest concave blobs near |x| ~ .07-.12
cost = 0.02 + (1 - cn) ** 3
def corner(sign):
    m = np.zeros_like(cn, bool); xs = X0 + np.arange(W_) * PX; ys = Y1 - np.arange(H_) * PX
    m[np.ix_((ys > CFG['mouth'].get('corner_win', [0.07 + DY, 0.14 + DY])[0]) & (ys < CFG['mouth'].get('corner_win', [0.07 + DY, 0.14 + DY])[1]), (sign * xs > 0.06) & (sign * xs < 0.13))] = True
    k = np.argmax(np.where(m, cn, -1)); return np.unravel_index(k, cn.shape)
cL, cR = corner(1), corner(-1)
cen = (int((Y1 - CFG['mouth'].get('crease_y_center', 0.065)) / PX), int((0 - X0) / PX))
idx = lambda rc: rc[0] * W_ + rc[1]
# grid graph (8-neighbour)
r, c = np.mgrid[0:H_, 0:W_]; ii = r * W_ + c; rows, cols, vals = [], [], []
for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
    a = ii[max(0, -dr):H_ - max(0, dr), max(0, -dc):W_ - max(0, dc)]; b = ii[max(0, dr):H_ - max(0, -dr) if dr < 0 else H_, max(0, dc):W_ + min(0, dc)] if False else None
for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
    r0 = slice(0, H_ - dr); c0 = slice(max(0, -dc), W_ - max(0, dc)); r1 = slice(dr, H_); c1 = slice(max(0, dc), W_ - max(0, -dc))
    a = ii[r0, c0].ravel(); b = ii[r1, c1].ravel(); wgt = 0.5 * (cost.ravel()[a] + cost.ravel()[b]) * np.hypot(dr, dc)
    rows += [a, b]; cols += [b, a]; vals += [wgt, wgt]
G = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(H_ * W_, H_ * W_))
def path(a, b):
    d, pr = cg.dijkstra(G, indices=idx(a), return_predecessors=True); k = idx(b); out = [k]
    while k != idx(a): k = pr[k]; out.append(k)
    return out[::-1]
pth = path(cL, cen) + path(cen, cR)[1:]
pr_, pc_ = np.array(pth) // W_, np.array(pth) % W_
xs = X0 + pc_ * PX; ys = Y1 - pr_ * PX; zs = zb[pr_, pc_]
# smooth and resample
k = 31; ker = np.ones(k) / k
sm = lambda a: np.convolve(np.pad(a, k // 2, mode='edge'), ker, 'valid')
xs, ys, zs = sm(xs), sm(ys), sm(zs)
s = np.r_[0, np.cumsum(np.hypot(np.diff(xs), np.diff(ys)))]; t = np.linspace(0, s[-1], 181)
cx, cy, cz = (np.interp(t, s, a) for a in (xs, ys, zs))
cx = (cx - cx[::-1]) / 2; cy = (cy + cy[::-1]) / 2      # symmetrise
# front-most depth lookup with holes filled (nearest covered pixel)
hole = zb < -1; ii_ = nd.distance_transform_edt(hole, return_distances=False, return_indices=True); zf_ = zb[tuple(ii_)]
zf_ = nd.median_filter(zf_, 5)
def zat(x, y):
    c_ = np.clip(((np.asarray(x) - X0) / PX).astype(int), 0, W_ - 1); r_ = np.clip(((Y1 - np.asarray(y)) / PX).astype(int), 0, H_ - 1); return zf_[r_, c_]
o2 = np.argsort(cx); cx, cy = cx[o2], cy[o2]
xc = float(cx.max())
cw = np.sqrt(np.clip(1 - (cx / xc) ** 2, 0, 1))
TOP = 0.0016 + 0.0024 * cw ** 0.6                 # band above the crease (lip underside at the centre)
HH = 0.0012 + 0.0009 * cw ** 0.6                  # slit height below the crease
ZF = zat(cx, cy + TOP + 0.002); ZC = zat(cx, cy - HH - 0.001)
ZF = (ZF + ZF[::-1]) / 2
# inner corner of the lip (back of the upper-lip shelf, where it meets the chin): the real mouth line in 3D
qb = Q[used & (np.abs(Q[:, 0]) < 0.125) & (Q[:, 1] > 0.02 + DY) & (Q[:, 1] < 0.14 + DY) & (Q[:, 2] > CFG['mouth'].get('zmin', 0.74) + 0.02)]
zc_ = []
for x0, y0, z0 in zip(cx, cy, ZC):
    s_ = qb[(np.abs(qb[:, 0] - x0) < 0.0012) & (np.abs(qb[:, 1] - y0) < 0.02) & (np.abs(qb[:, 2] - z0) < 0.03)]
    if len(s_) < 5: zc_.append(np.nan); continue
    sc = (z0 - s_[:, 2]) - np.abs(s_[:, 1] - y0); zc_.append(s_[np.argmax(sc), 2])
zc_ = np.array(zc_); ok = np.isfinite(zc_); zc_ = np.interp(np.arange(len(zc_)), np.flatnonzero(ok), zc_[ok])
k_ = 5; ZC = np.convolve(np.pad(zc_, k_, mode='edge'), np.ones(2 * k_ + 1) / (2 * k_ + 1), 'valid')
# snap the corner curve onto the surface (the hero is not exactly symmetric), keep it smooth
from scipy.spatial import cKDTree as _KD
_t = _KD(qb); cyy = cy.copy()
for _ in range(3):
    _, j_ = _t.query(np.c_[cx, cyy, ZC]); sn = qb[j_]
    cyy = np.convolve(np.pad(sn[:, 1], 3, mode='edge'), np.ones(7) / 7, 'valid'); ZC = np.convolve(np.pad(sn[:, 2], 3, mode='edge'), np.ones(7) / 7, 'valid')
cy = cyy
np.savez(WORK / 'mouth_crease.npz', x=cx, y=cy, ZF=ZF, ZC=ZC); _d, _ = _KD(qb).query(np.c_[cx, cy, ZC]); print('corner curve off-surface mm max', round(_d.max() * 1000, 2))
# same keys as before for the cut / parts / weights steps: xs, YE (crease y), ZF (upper-lip front z), ZC (lower-lip z), H, TOP, xc
np.savez(WORK / 'mouth_curve.npz', xs=cx, YE=cy, ZF=ZF, ZC=ZC, H=HH, TOP=TOP, xc=xc)
cz = ZC
img = Image.fromarray((255 * (1 - cn)).astype(np.uint8)).convert('RGB'); d = ImageDraw.Draw(img)
d.line([((x - X0) / PX, (Y1 - y) / PX) for x, y in zip(cx, cy)], fill=(255, 0, 0), width=2)
img.save(QA / 'mouth_crease.png')
print('crease ends', (cx[0], cy[0], cz[0]), (cx[-1], cy[-1], cz[-1]), 'centre', (cx[90], cy[90], cz[90]), 'length m', s[-1])
