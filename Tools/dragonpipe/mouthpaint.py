"""Clean mouth inside for adults whose open mouth was sculpted by the generator: gum, tongue and throat colours painted by 3D position on the
existing surface, tooth bumps ivory. Geometry and weights of the body stay as they are.
usage: py mouthpaint.py <model> <in.glb> <out.glb>   (debug picture with --show out.jpg)"""
import sys, cv2, numpy as np
np.seterr(all='ignore')
from gfix import *
from soft import View, raster, unit
from rigposes import rot, skin
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
CFG = dict(dragon_e_adult_v3=dict(close=9), dragon_k_adult=dict(close=12, bump=.0012), dragon_i_adult=dict(close=12, bump=.0012), dragon_b_adult_v3=dict(bump=.0012), dragon_a_adult=dict(bump=.0012), dragon_c_adult=dict(close=12, bump=.0012))
D = dict(gum=(172, 62, 66), tongue=(208, 98, 100), deep=(62, 14, 20), tooth=(238, 230, 208), n=9, size=.0105, close=None, vis=.012)


def closed_pose(V, m, deg):
    M = V.P.rest.copy(); j = V.P.ix['jaw']; R = rot((1, 0, 0), -deg); kids = [i for i in range(len(V.P.n)) if i == j]
    for i in range(len(V.P.n)):
        if V.P.par[i] in kids and i not in kids: kids.append(i)
    for i in kids: M[i, :3, :3] = R @ M[i, :3, :3]; M[i, :3, 3] = V.P.H[j]+R @ (M[i, :3, 3]-V.P.H[j])
    return skin(m, M @ V.G.ibm)


def seen(Q, F, c, width, dirs, px=420):
    n = np.zeros(len(F), int)
    for d in dirs:
        r = unit(np.cross((0, 1, 0), d)) if abs(d[1]) < .99 else np.array([1., 0, 0]); u = np.cross(d, r); k = px/width; R = Q-c; S = np.stack([R @ r*k+px/2, px/2-R @ u*k, -(R @ d)], 1)
        n += np.bincount(raster(S, F, px, px, False)[1].ravel().clip(0), minlength=len(F))*(np.arange(len(F)) > 0)
    return n


def region(V, m, c):
    """interior weight per vertex: faces that cannot be seen from outside once the jaw is shut"""
    z = V.size; H = V.P.H; ix = V.P.ix; jaw = H[ix['jaw']]; tip = H[ix['lip_upper']] if 'lip_upper' in ix else H[ix['jaw']]+np.array([0, 0, .1*z]); ctr = (jaw+tip)/2; F = m['F']; mid = m['P'][F].mean(1); near = np.linalg.norm(mid-ctr, axis=1) < .11*z
    i = np.arange(90)+.5; ph = np.arccos(1-2*i/90); th = np.pi*(1+5**.5)*i; dirs = np.c_[np.cos(th)*np.sin(ph), np.cos(ph), np.sin(th)*np.sin(ph)]; dirs = dirs[dirs[:, 2] > -.35]
    if c['close'] is None:                                                         # smallest angle at which no light comes through the mouth from the side
        best = None
        for deg in range(4, 40, 2):
            Q = closed_pose(V, m, deg); k = 420/(.16*z); S = np.stack([-(Q[:, 2]-ctr[2])*k+210, 210-(Q[:, 1]-ctr[1])*k, -Q[:, 0]], 1); I = raster(S, F, 420, 420, False)[1] >= 0; gap = ndi.binary_fill_holes(I) & ~I; col = 0
            for x in range(60, 360, 4): y = np.flatnonzero(I[:, x]); col += 0 if len(y) < 2 else int((~I[y[0]:y[-1], x]).sum())
            if best is None or col < best[0]-15: best = (col, deg)
        c = dict(c, close=best[1]+1); print('closing angle', c['close'], 'light left', best[0])
    Q = closed_pose(V, m, c['close']); n = seen(Q, F, Q[np.unique(F[near])].mean(0), .26*z, dirs); a = np.linalg.norm(np.cross(m['P'][F[:, 1]]-m['P'][F[:, 0]], m['P'][F[:, 2]]-m['P'][F[:, 0]]), axis=1)/2
    exp = n/(a/(.26*z/420)**2*len(dirs)+1e-9); sh = shells(weld(m['P']), F)[F[:, 0]]; inn = (sh == np.bincount(sh).argmax()) & near & (exp < c['vis']*2) & (mid[:, 2] > jaw[2]-.03*z); return inn, exp, c


def main(name, src, dst, show=None):
    c = {**D, **CFG.get(name, {})}; E = Edit(src); V = View(src); m = E.mesh[E.px]; P, F = m['P'], m['F']; z = V.size; H = V.P.H; ix = V.P.ix; inn, exp, c = region(V, m, c)
    w = weld(P); nw = w.max()+1; ed = np.r_[F[:, :2], F[:, 1:], F[:, [2, 0]]]; A = coo_matrix((np.ones(len(ed)*2), (np.r_[w[ed[:, 0]], w[ed[:, 1]]], np.r_[w[ed[:, 1]], w[ed[:, 0]]])), shape=(nw, nw)).tocsr(); A.data[:] = 1; dg = np.asarray(A.sum(1)).ravel()+1e-9
    x = np.zeros(nw); cnt = np.zeros(nw)
    for k in range(3): np.add.at(x, w[F[:, k]], inn.astype(float)); np.add.at(cnt, w[F[:, k]], 1)
    x /= np.maximum(cnt, 1); x0 = x.copy()
    for _ in range(3): x = .5*x+.5*(A @ x)/dg
    q = x > .5; _, l = __import__('scipy.sparse.csgraph', fromlist=['x']).connected_components(A[q][:, q], directed=False); lab = np.full(nw, -1); lab[q] = l; jw = np.zeros(nw); lipd = np.zeros(nw); np.maximum.at(lipd, w, (m['W']*np.array([n.startswith(('lip', 'jaw')) for n in E.G.jnames])[m['J']]).sum(1)); g = np.bincount(l, lipd[q]+.05).argmax(); keep = lab == g
    for _ in range(4): keep |= (A @ keep.astype(float)) > .65*dg                         # fill islands (old teeth) enclosed by the mouth
    y = keep.astype(float)
    for _ in range(2): y = .5*y+.5*(A @ y)/dg
    iv = y[w]; np.save(dst+'.iv.npy', iv); print('interior tris', int((iv[F] > .5).all(1).sum()), 'extent', (np.ptp(P[iv > .5], axis=0)/z).round(3))
    if show:
        V.paint = np.where((iv[F].mean(1) > .5)[:, None], (230, 60, 60), (170, 170, 170)); from soft import sheet; import cells; sheet([V.cell(s, wh=(480, 400), mark=False)[0] for s in cells.FACE2[2:]+['idle:jaw+0/0/.05:.8/0/.5:.18:rel']], 4, show); return
    X = np.zeros((nw, 3)); X[w] = P; Y = X.copy()                                         # old teeth = bumps that stand out of the smoothed mouth surface near its rim
    for _ in range(12): Y = .5*Y+.5*(A @ Y)/dg[:, None]
    N = np.zeros((nw, 3)); np.add.at(N, w, m['N']); N /= np.linalg.norm(N, axis=1)[:, None]+1e-9; h = ((X-Y)*N).sum(1)/z; rim = (~keep).astype(float)
    for _ in range(5): rim = np.maximum(rim, ((A @ rim)/dg > .02))
    tv = (((h > c['bump']) & keep & (rim > 0)).astype(float) if c.get('bump') else np.zeros(nw))[w]; print('tooth vertices', int(tv.sum()))
    paint(E, V, c, iv, tv); E.save(dst)


def paint(E, V, c, iv, tv):
    """interior texels get a colour from their 3D position: gum, tongue strip on the jaw, dark throat; relief kept from the old luminance"""
    m = E.mesh[E.px]; P, F, uv = m['P'], m['F'], m['uv']; B = E.maps['basecolor']; S = B.shape[0]; low = np.array([n.startswith(('jaw', 'lip_lower', 'tongue')) for n in E.G.jnames]); jw = (m['W']*low[m['J']]).sum(1)
    q = iv > .5; z0, z1 = np.percentile(P[q, 2], [3, 97]); cx = np.median(P[q, 0]); f = F[(iv[F] > .02).any(1)]; new = np.zeros((S, S, 3), np.float32); al = np.zeros((S, S), np.float32)
    bins = np.linspace(z0, z1, 9); hw = np.array([np.percentile(np.abs(P[q & (np.abs(P[:, 2]-b) < (z1-z0)/7), 0]-cx), 92) if (q & (np.abs(P[:, 2]-b) < (z1-z0)/7)).sum() > 5 else 0 for b in bins])
    for t in f:
        T = uv[t]*S-.5; lo = np.floor(T.min(0)-1.5).astype(int); hi = np.ceil(T.max(0)+1.5).astype(int)
        if (hi-lo).max() > 900: continue
        X, Y = np.meshgrid(np.arange(lo[0], hi[0]+1), np.arange(lo[1], hi[1]+1)); d = (T[1, 0]-T[0, 0])*(T[2, 1]-T[0, 1])-(T[2, 0]-T[0, 0])*(T[1, 1]-T[0, 1])
        if abs(d) < 1e-9: continue
        a = ((X-T[0, 0])*(T[2, 1]-T[0, 1])-(T[2, 0]-T[0, 0])*(Y-T[0, 1]))/d; b = ((T[1, 0]-T[0, 0])*(Y-T[0, 1])-(X-T[0, 0])*(T[1, 1]-T[0, 1]))/d; e = 1.3/max(np.sqrt(abs(d)), 1); k = (a > -e) & (b > -e) & (a+b < 1+e); a, b, x, y = a[k].clip(0, 1), b[k].clip(0, 1), X[k] % S, Y[k] % S; w = np.stack([1-a-b, a, b], 1)
        p = w @ P[t]; j = w @ jw[t]; i = w @ iv[t]; s = ((p[:, 2]-z0)/(z1-z0)).clip(0, 1); h = np.interp(p[:, 2], bins, hw)+1e-6; g = np.array(c['gum'], float)*np.ones((len(p), 1)); tg = ((.62-np.abs(p[:, 0]-cx)/h)/.14).clip(0, 1)*(j > .5); g = g*(1-tg[:, None])+np.array(c['tongue'], float)*tg[:, None]; dk = ((.45-s)/.45).clip(0, 1)[:, None]**.8*.85; g = g*(1-dk)+np.array(c['deep'], float)*dk
        tt = (((w @ tv[t]-.45)/.2).clip(0, 1)*(tg < .5))[:, None]; g = g*(1-tt)+np.array(c['tooth'], float)*tt
        al[y, x] = np.maximum(al[y, x], ((i-.25)/.35).clip(0, 1)); new[y, x] = g
    old = B[..., :3].astype(np.float32); lum = old.mean(2); rel = (lum/(cv2.GaussianBlur(lum, (0, 0), 6)+8)).clip(.8, 1.15)[..., None]; a = al[..., None]; B[..., :3] = (old*(1-a)+(new*(.6+.4*rel)).clip(0, 255)*a).round().astype(np.uint8)
    o = E.maps['orm']; o[..., 1] = (o[..., 1]*(1-al)+95*al).astype(np.uint8); o[..., 2] = (o[..., 2]*(1-al)).astype(np.uint8); n = E.maps['normal'].astype(np.float32); E.maps['normal'][..., :3] = (n[..., :3]*(1-.6*a)+np.array((128, 128, 255))*.6*a).astype(np.uint8); print('painted texels', int((al > .5).sum()))


if __name__ == '__main__': a = sys.argv; main(a[1], a[2], a[3], a[5] if '--show' in a else None)
