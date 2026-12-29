"""Closed eyelids that belong to the face: both lids of an eye get one own atlas block (azimuthal projection of the closed eye), painted from
the colour of the skin around that eye (smooth field, so the lid follows light and dark sides), real skin detail from the clean patch the lids
already used (random patches, no mirror pattern), a soft lash line and contact shade at the rim. Ragged near-black texels on the skin rim become
soft shade. Vertices, triangles, bones, weights and clips stay as they are; every LOD gets the same block.
usage: py lidblend.py <in.glb> <out.glb> [n=256] [detail=.8] [rim=.55] [fold=.5] [shade=.26] [lift=1] [flat=.5] [h=0] [wide=1.06] [ext=.3] [spotr=1.4] [cov=0] [reach=1.6] [spot=0] [far=2.3] [hue=.05] [pu=u0/v0/u1/v1]     rim=0 leaves the skin rim alone, spot=.08 also recolours off-colour texels (eye paint on skin)"""
import os, sys, numpy as np
os.environ.setdefault('DRAGONPIPE_SPECIES', 'dragon_j_adult')
from gfix import *
from soft import View, raster, unit
from rigposes import skin
from glbskin import GlbRig
from scipy.spatial import cKDTree
TMAX = 1.35                                                                       # block half size in radians from the lid centre


def frame(V, E, m, q):
    """closed-eye frame in head space of the rest pose: centre, radius, forward/right/up"""
    c, r = ball(E, m, q); d = E.dom(m); L = np.isin(d, [E.ix[f'eyelid_{k}_{q}'] for k in ('upper', 'lower')]); P = closed(V, m)[L]-c; w = unit(np.median(P/np.linalg.norm(P, axis=1)[:, None], 0)); x = unit(np.cross((0, 1, 0), w)); return c, r, w, x, np.cross(w, x)


def closed(V, m):
    """vertices with shut lids, head kept at rest"""
    M = V.bones('sleep', 1.5) if 'sleep' in V.G.anims else V.bones('blink', .18); h = V.P.ix['head']; A = V.P.rest[h] @ np.linalg.inv(M[h]); M = np.stack([A @ x for x in M]); return skin(m, M @ V.G.ibm)


def azi(P, f):
    c, r, w, x, u = f; d = P-c; R = np.linalg.norm(d, axis=1); d = d/R[:, None]; t = np.arccos(np.clip(d @ w, -1, 1)); a, b = d @ x, d @ u; k = np.hypot(a, b)+1e-9; return np.c_[a/k*t, b/k*t], R/r


def bil(T, uv):
    S = T.shape[0]; p = uv*S-.5; i = np.floor(p).astype(int); f = p-i; g = lambda a, b: T[(i[:, 1]+b) % S, (i[:, 0]+a) % S].astype(float); return (g(0, 0)*((1-f[:, 0])*(1-f[:, 1]))[:, None]+g(1, 0)*(f[:, 0]*(1-f[:, 1]))[:, None]+g(0, 1)*((1-f[:, 0])*f[:, 1])[:, None]+g(1, 1)*(f[:, 0]*f[:, 1])[:, None])


def bomb(T, lo, hi, X, dens, rng):
    """skin detail (1 = mean) at metric positions X: overlapping random cut-outs of the clean patch, true body scale"""
    size = (hi-lo).min(); cell = .55*size/dens; k0 = X/cell; base = np.floor(k0).astype(int); base -= base.min(0)-1; n = base.max(0)+4; off = rng.random((*n, 2)); jit = rng.random((*n, 2)); rot_ = rng.random(n)*6.283; k0 = k0-np.floor(k0).min(0)+1; s = np.zeros((len(X), 3)); w2 = np.zeros(len(X)); blur = T[int(lo[1]*len(T)):int(hi[1]*len(T))+1, int(lo[0]*len(T)):int(hi[0]*len(T))+1].reshape(-1, 3).astype(float); mu = blur.mean(0)
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            i, j = base[:, 0]+a, base[:, 1]+b; d = k0-(np.stack([i, j], 1)+jit[i, j]); w = np.clip(1-np.hypot(d[:, 0], d[:, 1])/1.05, 0, 1)**4; c, q = np.cos(rot_[i, j]), np.sin(rot_[i, j]); e = np.stack([c*d[:, 0]-q*d[:, 1], q*d[:, 0]+c*d[:, 1]], 1)*cell*dens; p = lo+(np.abs(((lo*0+off[i, j]*(hi-lo)+e)/(hi-lo)) % 2-1))*(hi-lo); s += w[:, None]*(bil(T, p)-mu); w2 += w**2
    return 1+s/np.sqrt(w2+1e-9)[:, None]/(mu+1e-9)


def lash_curve(Z, FF, dd, RR, E, q, XY, K=1024, deg=4, e=.3):
    """signed angular distance of XY to the line where the shut lids meet (+ = upper lid) and the position along it (-1..1). The line is a low-order
    curve through the rim of the upper lid, measured on a fine raster, so neither the mesh edge nor the texel grid can make steps"""
    s = np.c_[(Z[:, 0]/TMAX+1)*K/2, (1-Z[:, 1]/TMAX)*K/2, -RR]; I = raster(s, FF, K, K, False)[1]; up = (I >= 0) & (dd[I.clip(0)] == E.ix['eyelid_upper_'+q]); lo = (I >= 0) & (dd[I.clip(0)] == E.ix['eyelid_lower_'+q])
    if np.nonzero(up)[0].mean() > np.nonzero(lo)[0].mean(): up, lo = lo, up                # some rigs: the bones are named the other way round
    xs, ys = [], []
    for x in range(K):
        a, b = np.flatnonzero(up[:, x]), np.flatnonzero(lo[:, x])
        if len(a) and len(b) and b[-1] > a[0]: y = a[a < b[-1]]; y = y[-1]+1; hit = int(lo[y:y+60, x].any()); xs += [x]*hit; ys += [y]*hit
    x, y = ((np.array(xs)+.5)/K*2-1)*TMAX, (1-np.array(ys)/K*2)*TMAX; c = np.polynomial.Polynomial.fit(x, y, deg); ok = np.ones(len(x), bool)
    for _ in range(4): r = np.abs(y-c(x)); ok = r < max(3*np.median(r[ok]), .04); c = np.polynomial.Polynomial.fit(x[ok], y[ok], deg)
    a, b = np.percentile(x[ok], [.5, 99.5]); t = np.linspace(a-e, b+e, 2500); dc = c.deriv(); L = np.c_[t, np.where(t < a, c(a)+dc(a)*(t-a), np.where(t > b, c(b)+dc(b)*(t-b), c(t)))]; d, i = cKDTree(L).query(XY); print(q, 'lash from', a.round(2), 'to', b.round(2), 'fit error', np.abs(y-c(x))[ok].max().round(3)); return d*np.sign(XY[:, 1]-L[i, 1]+1e-12), 2*(t[i]-a)/(b-a)-1


def rim_depth(V, E, m, q, f, K=256, pct=50):
    """how far in front of the eye centre (in radii, along the view axis) the shut lids meet the skin around them"""
    Q = closed(V, m); c, r = f[:2]; F = m['F']; dom = E.dom(m); lids = [E.ix[f'eyelid_{k}_{q}'] for k in ('upper', 'lower')]; Z, R = azi(Q, f); near = np.linalg.norm(Q-c, axis=1) < 3*r; FF = F[near[F].all(1) & (np.abs(Z[F]).max((1, 2)) < TMAX*1.4) & (np.ptp(Z[F], axis=1).max(1) < 1)]
    B, I = raster(np.c_[(Z[:, 0]/TMAX+1)*K/2, (1-Z[:, 1]/TMAX)*K/2, -R], FF, K, K, False)[:2]; lid = (I >= 0) & np.isin(dom[FF][:, 0], lids)[I.clip(0)]; lid = ndi.binary_opening(lid, iterations=2); edge = lid & ~ndi.binary_erosion(lid, iterations=2); y, x = np.nonzero(edge)
    t = np.hypot(((x+.5)/K*2-1)*TMAX, (1-(y+.5)/K*2)*TMAX); return float(np.percentile(-B[edge]*np.cos(t), pct))


def flatten(src, dst, s=.5, h=0., wide=1.06):
    """a shut lid is not a ball: while the lids close they flatten along the view axis of the eye (their local y) towards the plane of the eye rim, so the edge
    stays on the skin, and the eyeball sinks back behind them; they also get a little wider so that both corners tuck under the skin. Written into every clip as scale and translation keys; the open eye does not change"""
    from scipy.spatial.transform import Rotation as Q
    V = View(src); G = V.G; g, b = read(src); b = bytearray(b); E = Edit(src); m = E.mesh[E.px]; ix = V.P.ix; rest = lambda j, k, d: np.array(g['nodes'][j].get(k, d), float)
    par = V.P.rest[ix['head']][:3, :3].T; info = {}
    for q in 'LR': f = frame(V, E, m, q); info[q] = (*f[:3], h or rim_depth(V, E, m, q, f)); print(q, 'rim depth', round(info[q][3], 2))
    IB = G.ibm.copy()
    for q in 'LR':                                                                   # a lid bone whose axes do not follow the eye is turned in place (rest pose, bind matrix and keys together)
        c, r, w, x, up = frame(V, E, m, q)
        for k in ('upper', 'lower'):
            i = ix[f'eyelid_{k}_{q}']; j = G.joints[i]; B = V.P.rest[i][:3, :3]; h_ = ix['head']; M = V.bones('blink', .18); R = (V.P.rest[h_] @ np.linalg.inv(M[h_]) @ M[i])[:3, :3] @ B.T; wl = B.T @ R.T @ w
            ax = int(np.abs(wl).argmax()); C = None
            if abs(wl[ax]) < .9 or ax != 1: T_ = np.stack([x, w, np.cross(x, w)], 1); C = B.T @ R.T @ T_; C = Q.from_matrix(C); print('turn', k, q, round(float(np.degrees(C.magnitude())), 1), 'deg')
            if C is None: continue
            g['nodes'][j]['rotation'] = (Q.from_quat(rest(j, 'rotation', [0, 0, 0, 1]))*C).as_quat().tolist(); IB[i] = np.linalg.inv(np.r_[np.c_[C.as_matrix(), np.zeros(3)], [[0, 0, 0, 1]]]) @ IB[i]
            for a in g['animations']:
                for cn in a['channels']:
                    if cn['target'] == dict(node=j, path='rotation'): sm = a['samplers'][cn['sampler']]; sm['output'] = add_acc(g, b, (Q.from_quat(acc(g, b, sm['output']).astype(float))*C).as_quat().astype(np.float32), 5126, 'VEC4', target=None)
    for sk in g['skins']: assert sk['joints'] == G.joints
    nib = add_acc(g, b, IB.transpose(0, 2, 1).reshape(-1, 16).astype(np.float32), 5126, 'MAT4', target=None)
    for sk in g['skins']: sk['inverseBindMatrices'] = nib
    bl = next(a for a in g['animations'] if a['name'] == 'blink'); full = {}
    for i in V.P.ix.values():
        if V.P.n[i].startswith('eyelid'): j = G.joints[i]; sm = next(bl['samplers'][c['sampler']] for c in bl['channels'] if c['target'] == dict(node=j, path='rotation')); full[i] = np.degrees((Q.from_quat(rest(j, 'rotation', [0, 0, 0, 1])).inv()*Q.from_quat(acc(g, b, sm['output']).astype(float))).magnitude()).max()
    for a in g['animations']:
        ch = {(c['target']['node'], c['target']['path']): a['samplers'][c['sampler']] for c in a['channels']}
        def key(j, path, ti, v): a['channels'].append(dict(sampler=len(a['samplers']), target=dict(node=j, path=path))); a['samplers'].append(dict(input=ti, output=add_acc(g, b, v.astype(np.float32), 5126, 'VEC3', target=None), interpolation='LINEAR'))
        def shift(j, ti, d):
            t0 = rest(j, 'translation', [0, 0, 0]); sm = ch.get((j, 'translation'))
            if sm: t0 = acc(g, b, sm['output']).astype(float); assert len(t0) == len(d), a['name']; sm['output'] = add_acc(g, b, (t0+d).astype(np.float32), 5126, 'VEC3', target=None)
            else: key(j, 'translation', ti, t0+d)
        for q in 'LR':
            c, r, w, hq = info[q]; best = None
            for k in ('upper', 'lower'):
                i = ix[f'eyelid_{k}_{q}']; j = G.joints[i]; assert V.P.par[i] == ix['head']
                if (j, 'rotation') not in ch: continue
                sm = ch[(j, 'rotation')]; r0 = rest(j, 'rotation', [0, 0, 0, 1]); u = np.clip(np.degrees((Q.from_quat(r0).inv()*Q.from_quat(acc(g, b, sm['output']).astype(float))).magnitude())/full[i], 0, 1)
                if u.max() < .02: continue
                sc = np.stack([1+(wide-1)*u, 1-(1-s)*u, np.ones(len(u))], 1); key(j, 'scale', sm['input'], sc); shift(j, sm['input'], u[:, None]*(par @ (w*r*hq*(1-s)))); best = (sm['input'], u) if best is None or u.max() > best[1].max() else best
            if best: shift(G.joints[ix['eye_'+q]], best[0], best[1][:, None]*(par @ (-w*r*((1-s)*(1-hq)+.04))))
    write(dst, g, compact(g, bytes(b), {}))


def rooms(E, n, pad):
    """largest size <= n with two free atlas blocks, and their corners"""
    O0 = E.occupancy(2)
    for k in [k for k in (400, 320, 288, 256, 224, 208, 192, 176, 160, 144, 128, 112, 96, 80) if k <= n]:
        O = O0.copy(); h = k+2*pad; at = []
        for _ in range(2):
            I = np.pad(np.cumsum(np.cumsum(O, 0, dtype=np.int32), 1, dtype=np.int32), ((1, 0), (1, 0))); G = (I[h:, h:]-I[:-h, h:]-I[h:, :-h]+I[:-h, :-h]) == 0
            if not G.any(): break
            y, x = np.unravel_index(G.argmax(), G.shape); at.append((int(y), int(x))); O[y:y+h, x:x+h] = True
        if len(at) == 2: return k, at
    raise SystemExit('no free atlas block')


def cover(E, V, q, f, uv, K=500):
    """open eye: parts of the eyeball that look out through a slit beside the socket get a skin-coloured sheet rigid to the head, a hair in front of the ball"""
    m = E.mesh[E.px]; F = m['F']; eye = (E.dom(m)[F] == E.ix['eye_'+q]).all(1); c, r, w, x, u = f; sg = 1 if q == 'L' else -1; P = m['P']; big = []; near = np.linalg.norm(P-c, axis=1) < 4*r; FF = F[near[F].all(1)]; ey = eye[near[F].all(1)]; dirs = []
    for d in ((.7, .05, .7), (.2, .05, 1), (1, .05, .15), (0, .3, 1), (.4, -.3, 1), (-.25, .1, 1), (.5, .5, .8)):
        d = unit(np.array([sg*d[0], d[1], d[2]])); a = unit(np.cross((0, 1, 0), d)); b = np.cross(d, a); k = K/(3.2*r); R = P-c; I = raster(np.stack([R @ a*k+K/2, K/2-R @ b*k, -(R @ d)], 1), FF, K, K, False)[1]; M = (I >= 0) & ey[I.clip(0)]; l, n = ndi.label(ndi.binary_opening(M, iterations=1)); size = np.bincount(l.ravel())[1:]
        if n: B = P[FF[I[l == size.argmax()+1]]].mean(1)-c; big.append(B/np.linalg.norm(B, axis=1)[:, None])
        if n < 2: continue
        o = np.isin(l, np.flatnonzero(size < .2*size.max())+1); C = P[FF[I[o]]].mean(1)-c; dirs.append(C/np.linalg.norm(C, axis=1)[:, None])
    if not dirs: print(q, 'no slit'); return
    tr = cKDTree(np.concatenate(dirs)); bg = cKDTree(np.concatenate(big))
    for e in E.mesh.values():
        fe = e['F'][(E.dom(e)[e['F']] == E.ix['eye_'+q]).all(1)]; C = e['P'][fe].mean(1)-c; C /= np.linalg.norm(C, axis=1)[:, None]; hit = (tr.query(C)[0] < .05) & (bg.query(C)[0] > .02); t = fe[hit]
        if not len(t): continue
        v, i = np.unique(t, return_inverse=True); n = len(v); J = np.zeros((n, 4), e['J'].dtype); J[:, 0] = E.ix['head']; W = np.zeros((n, 4)); W[:, 0] = 1; E.add(e, c+(e['P'][v]-c)*1.02, np.tile(uv, (n, 1)), J, W, i.reshape(-1, 3)); print(q, 'slit covered', len(t))


def main(src, dst, n=256, detail=.8, rim=.55, fold=.5, pu=None, shade=.26, lift=1., reach=1.6, spot=0., far=2.3, hue=.05, flat=.5, h=0., wide=1.06, ext=.3, spotr=1.4, cov=0.):
    flatten(src, dst, flat, h, wide); src = dst; E = Edit(src); V = View(src); m = E.mesh[E.px]; T = E.maps['basecolor']; S = len(T); T0 = T.copy(); rng = np.random.default_rng(7); lid = [E.ix[k] for k in E.ix if k.startswith('eyelid')]; eyej = [E.ix['eye_L'], E.ix['eye_R']]; px = E.px
    pad = 4; n, at = rooms(E, n, pad); print('atlas', S, 'block', n)
    low = T.reshape(S//8, 8, S//8, 8, 3).mean((1, 3)); dom = E.dom(m); F = m['F']; isl = np.isin(dom[F], lid).all(1); uvr = np.ptp(m['uv'][F], axis=1).max(1); real = isl & (uvr > 1e-5); L = m['uv'][F[real]].reshape(-1, 2); lo, hi = (np.percentile(L, 1, 0), np.percentile(L, 99, 0)) if pu is None else (np.array(pu[:2]), np.array(pu[2:]))
    P = m['P']; a3 = np.linalg.norm(np.cross(P[F[:, 1]]-P[F[:, 0]], P[F[:, 2]]-P[F[:, 0]]), axis=1); du, dv = m['uv'][F[:, 1]]-m['uv'][F[:, 0]], m['uv'][F[:, 2]]-m['uv'][F[:, 0]]; au = np.abs(du[:, 0]*dv[:, 1]-du[:, 1]*dv[:, 0]); C = P[F].mean(1); blocks = {}; F = F.copy(); M0 = {k: v.copy() for k, v in m.items() if k != 'node'}
    for q in 'LR':
        f = frame(V, E, M0, q); c, r = f[:2]; d = np.linalg.norm(C-c, axis=1)/r; body = ~np.isin(dom[F], lid+eyej).any(1); fn = np.cross(P[F[:, 1]]-P[F[:, 0]], P[F[:, 2]]-P[F[:, 0]]); out = ((C-c)*fn).sum(1) > 0; dens = np.sqrt(np.median((au/np.maximum(a3, 1e-12))[body & (d > 1.3) & (d < 3)]))
        near = body & out & (d > 1.15) & (d < far) & (a3 > np.percentile(a3[body], 5)); u = M0['uv'][F[near]].mean(1) % 1; col = low[(u[:, 1]*len(low)).astype(int) % len(low), (u[:, 0]*len(low)).astype(int) % len(low)]; pos, _ = azi(C[near], f); ok = np.linalg.norm(pos, axis=1) < 2.2; col, pos = col[ok], pos[ok]
        lum = col.mean(1); ch = col/(col.sum(1)[:, None]+1e-6); med = np.median(ch, 0); g = (np.linalg.norm(ch-med, axis=1) < hue) & (lum > .85*np.median(lum)); col, pos = col[g], pos[g]; print(q, 'skin samples', len(col), 'mean', col.mean(0).round(), 'dens', round(dens*S), 'px/unit; patch px', ((hi-lo)*S).round())
        N = n; y, x = np.mgrid[:N, :N]; XY = np.c_[((x.ravel()+.5)/N*2-1)*TMAX, (1-(y.ravel()+.5)/N*2)*TMAX]
        g8 = np.linspace(-TMAX, TMAX, 41); GX = np.stack(np.meshgrid(g8, -g8), -1).reshape(-1, 2); d2 = ((GX[:, None]-pos[None])**2).sum(2); w = 1/(d2+.05)**1.5; field = (w @ col/w.sum(1)[:, None]).reshape(41, 41, 3); field = np.stack([np.asarray(Image.fromarray(field[..., k].astype(np.float32)).resize((N, N), Image.BICUBIC)) for k in range(3)], -1)
        # what is on top in the closed eye: 0 skin, 1 upper lid, 2 lower lid
        Q = closed(V, M0); mine = np.linalg.norm(Q-c, axis=1) < 3*r; Z, RR = azi(Q, f); FF = F[mine[F].all(1) & (np.abs(Z[F]).max((1, 2)) < TMAX*1.4) & (np.ptp(Z[F], axis=1).max(1) < 1)]; s2 = np.c_[(Z[:, 0]/TMAX+1)*N/2, (1-Z[:, 1]/TMAX)*N/2, -RR]; I = raster(s2, FF, N, N, False)[1]; dd = dom[FF][:, 0]; lab = np.where(I >= 0, np.select([dd == E.ix['eyelid_upper_'+q], dd == E.ix['eyelid_lower_'+q]], [1, 2], 0)[I.clip(0)], 0)
        rad = 2*TMAX/N; dskin = ndi.distance_transform_edt(ndi.binary_opening(lab > 0, iterations=1))*rad; vis = lab > 0; seam, along = lash_curve(Z, FF, dd, RR, E, q, XY, e=ext); seam, along = seam.reshape(N, N), along.reshape(N, N)
        D = bomb(T0, lo, hi, XY*r*1.1, dens, rng).reshape(N, N, 3); D = np.clip(1+(D-1)*detail, .55, 1.5)
        # fold shade from the real lid shape: hollows of the closed surface go darker, ridges lighter
        w3 = raster(s2, FF, N, N, False); zz = np.where(vis, -w3[0], np.nan); fill = np.where(vis, zz, 0).astype(float); sm = ndi.gaussian_filter(fill, N*.02)/(ndi.gaussian_filter(vis.astype(float), N*.02)+1e-6); cave = np.where(vis, ndi.gaussian_filter(np.where(vis, zz-sm, 0), 1.5), 0); cave = np.clip(cave/.012, -1, 1)*np.clip(dskin/.12, 0, 1)
        ao = 1-shade*np.exp(-(dskin/.10)**2)*vis; wide = max(.030, .8*rad)*(.45+.55*np.sqrt(np.clip(1-along**2, 0, 1))); lash = 1-.62*np.exp(-(seam/wide)**2)-.18*np.exp(-(np.where(seam > 0, seam/.07, seam/.13))**2); K = lift*field*D*(ao*lash*(1+fold*.35*cave))[..., None]; deep = np.array([1.0, .95, .93]); K = K*np.where(((ao*lash) < .8)[..., None], deep, 1)
        t = np.clip(K, 0, 255).astype(np.uint8); Y0, X0 = at['LR'.index(q)]; b = slice(Y0, Y0+N+2*pad), slice(X0, X0+N+2*pad); T[b] = np.pad(t, ((pad, pad), (pad, pad), (0, 0)), 'edge'); h = ndi.gaussian_filter(D.mean(2), 1); gx, gy = np.gradient(h, axis=1)*1.6, np.gradient(h, axis=0)*1.6; nn = np.stack([-gx, gy, np.ones_like(gx)], 2); nn /= np.linalg.norm(nn, axis=2)[..., None]
        E.maps['normal'][b] = np.pad(((nn*.5+.5)*255).round().astype(np.uint8), ((pad, pad), (pad, pad), (0, 0)), 'edge'); uo = (u[ok][g]*S).astype(int) % S; E.maps['orm'][b] = np.median(E.maps['orm'][uo[:, 1], uo[:, 0]], 0).astype(np.uint8)
        blocks[q] = (f, X0+pad, Y0+pad, field)
        for e in E.mesh.values():                                                     # reserve the block for the next free() call and set the new uvs
            de = E.dom(e); fe = e['F']; sel = np.isin(de[fe], [E.ix[f'eyelid_{k}_{q}'] for k in ('upper', 'lower')]).all(1) & (np.ptp(e['uv'][fe], axis=1).max(1) > 1e-5); v, i = np.unique(fe[sel], return_inverse=True); o = len(e['P'])
            for k in ('P', 'N', 'J', 'W'): e[k] = np.r_[e[k], e[k][v]]
            z = azi(closed(V, dict(e, P=e['P'][-len(v):], J=e['J'][-len(v):], W=e['W'][-len(v):])), f)[0]; z *= np.minimum(1, TMAX*.995/(np.abs(z).max(1)+1e-9))[:, None]
            e['uv'] = np.r_[e['uv'], np.c_[X0+pad+(z[:, 0]/TMAX+1)*N/2, Y0+pad+(1-z[:, 1]/TMAX)*N/2]/S]; e['F'][sel] = i.reshape(-1, 3)+o; E.drop(e, np.zeros(len(e['F']), bool))
    if rim: soften(E, blocks, rim, n, reach, spot, spotr)
    if cov:
        for q in 'LR': f, X0, Y0, _ = blocks[q]; cover(E, V, q, f, np.array([X0+.5*n, Y0+.12*n])/S)
    E.save(dst)


def soften(E, blocks, rim, N, reach=1.6, spot=0., spotr=1.4):
    """near-black or off-colour texels of the skin next to the eye opening: soft shade of the local skin colour"""
    T = E.maps['basecolor']; S = len(T); m = E.mesh[E.px]; P, F = m['P'], m['F']; dom = E.dom(m); skip = [E.ix[k] for k in E.ix if k.startswith(('eyelid', 'eye_', 'tongue', 'brow'))]; body = ~np.isin(dom[F], skip).any(1); tot = 0
    for q, (f, _, _, field) in blocks.items():
        d = np.linalg.norm(P[F].mean(1)-f[0], axis=1)/f[1]
        for t in F[body & (d < max(reach, spotr*bool(spot)))]:
            U = m['uv'][t]*S-.5; lo = np.floor(U.min(0)-1).astype(int); hi = np.ceil(U.max(0)+1).astype(int)
            if (hi-lo).max() > 300: continue
            X, Y = np.meshgrid(np.arange(lo[0], hi[0]+1), np.arange(lo[1], hi[1]+1)); D = (U[1, 0]-U[0, 0])*(U[2, 1]-U[0, 1])-(U[2, 0]-U[0, 0])*(U[1, 1]-U[0, 1])
            if abs(D) < 1e-9: continue
            a = ((X-U[0, 0])*(U[2, 1]-U[0, 1])-(U[2, 0]-U[0, 0])*(Y-U[0, 1]))/D; b = ((U[1, 0]-U[0, 0])*(Y-U[0, 1])-(X-U[0, 0])*(U[1, 1]-U[0, 1]))/D; e = .8/max(np.sqrt(abs(D)), 1); k = (a > -e) & (b > -e) & (a+b < 1+e)
            if not k.any(): continue
            p = P[t[0]]+a[k][:, None]*(P[t[1]]-P[t[0]])+b[k][:, None]*(P[t[2]]-P[t[0]]); z, R = azi(p, f); j = np.clip(((z[:, 0]/TMAX+1)*N/2).astype(int), 0, N-1), np.clip(((1-z[:, 1]/TMAX)*N/2).astype(int), 0, N-1); ref = field[j[1], j[0]]; x, y = X[k] % S, Y[k] % S; c = T[y, x].astype(float); s = c.mean(1)/(ref.mean(1)+1e-6)
            h = np.clip((rim+.12-s)/.2, 0, 1)*np.clip((reach-R)/.15, 0, 1); cd = np.linalg.norm(c/(c.sum(1)[:, None]+1e-6)-ref/ref.sum(1)[:, None], axis=1); h = np.clip(np.maximum(h, np.clip((cd-spot)/.03, 0, 1)*np.clip((1.4-R)/.1, 0, 1)+np.clip((c.min(1)/(ref.max(1)+1)-1.25)/.2, 0, 1)*np.clip((spotr-R)/.1, 0, 1)*(spotr > 1.4)), 0, 1) if spot else h; new = ref*(.62+.25*np.clip(s, 0, 1))[:, None]; T[y, x] = np.where(h[:, None] > 0, c*(1-h[:, None])+new*h[:, None], c).round().clip(0, 255).astype(np.uint8); tot += int((h > .5).sum())
    print('rim texels softened', tot)


if __name__ == '__main__':
    o = dict(a.split('=') for a in sys.argv[3:]); main(sys.argv[1], sys.argv[2], **{k: [float(x) for x in v.split('/')] if k == 'pu' else int(v) if k == 'n' else float(v) for k, v in o.items()})
