"""New eyelid shells for a finished game GLB: closed, they fill the eye opening up to its rim (old lids were a ball inside the socket).
usage: DRAGONPIPE_SPECIES=dragon_j_adult py lid_rebuild.py <in.glb> <out.glb> <model _work dir with face_meta.json + face_rims.npz>
Rigid on the same eyelid bones. Skin comes from a clean patch of the body's own atlas next to the eye (same UV for every map).
Lid turns that nearly close in a clip (>= 75 %) are scaled to the full closing angle, the one the shells are shaped for."""
import sys, json, pathlib, io, numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]/'dragonpipe_adult'))
from PIL import Image, ImageDraw
import shapely
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy import ndimage as ndi
from glbskin import GlbRig, qmat
from mh_common import read, write, acc
from mouth import replace
Image.MAX_IMAGE_PIXELS = None
NC, NR = {0: 57, 1: 33, 2: 17, 3: 9}, {0: 37, 1: 19, 2: 9, 3: 5}


def turn(G, clip, t, i, h, axis):
    W = G.world(clip, t); D = (W[G.joints[h]]@G.ibm[h])[:3, :3].T@(W[G.joints[i]]@G.ibm[i])[:3, :3]
    v = np.array([D[2, 1]-D[1, 2], D[0, 2]-D[2, 0], D[1, 0]-D[0, 1]])/2; return np.arctan2(v@axis, (np.trace(D)-1)/2)


def rodr(a, th):
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]); return np.eye(3)+np.sin(th)*K+(1-np.cos(th))*K@K


def ray_r(d, V, F):
    """distance from the origin to the nearest triangle along each direction (inf = none)"""
    out = np.full(len(d), np.inf); a, e1, e2 = V[F[:, 0]], V[F[:, 1]]-V[F[:, 0]], V[F[:, 2]]-V[F[:, 0]]
    q = np.cross(-a, e1); t0 = (q*e2).sum(1)
    for i, x in enumerate(d):
        p = np.cross(x, e2); det = (p*e1).sum(1); ok = abs(det) > 1e-14; f = np.where(ok, 1/np.where(ok, det, 1), 0)
        u = f*(p@np.zeros(3)-(p*a).sum(1)); v = f*(q@x); t = f*t0; k = ok & (u >= -1e-6) & (v >= -1e-6) & (u+v <= 1+1e-6) & (t > 1e-6)
        if k.any(): out[i] = t[k].min()
    return out


def patch(img, uv, F, cen, eyes, re, lum_ref, P):
    """largest clean square of body skin near the eye; returns centre + half size in uv"""
    S = 2048; k = img.shape[0]/S; m = Image.new('L', (S, S)); d = ImageDraw.Draw(m); dist = np.min([np.linalg.norm(cen-e, axis=1) for e in eyes], axis=0)
    for t in F[(dist > 1.45*re) & (dist < 3.2*re)]: d.polygon([tuple(uv[i]*S) for i in t], fill=255)
    M = np.asarray(m) > 0; I = np.asarray(Image.fromarray(img).resize((S, S), Image.BOX)).astype(float)
    dev = np.linalg.norm(ndi.uniform_filter(I, (5, 5, 1))-lum_ref, axis=2); chroma = lambda x: x/np.maximum(np.asarray(x).sum(-1, keepdims=True), 1); hue = np.linalg.norm(chroma(ndi.uniform_filter(I, (5, 5, 1)))-chroma(np.asarray(lum_ref, float)), axis=2); M &= (dev < max(34, np.percentile(dev[M], 72))) & (hue < .05)      # no marks, spots or mouth texels in the patch
    lum = img.astype(np.float32).mean(2); fine = np.sqrt(np.maximum(ndi.uniform_filter(lum**2, 9)-ndi.uniform_filter(lum, 9)**2, 0)); fine = np.asarray(Image.fromarray(fine).resize((S, S), Image.BOX)); flat = fine < .4*np.percentile(fine[M], 75)
    if (M & ~flat).sum() > 4000: M &= ~ndi.binary_opening(flat, iterations=2)      # flat filler texels (unbaked skin) are not skin
    n_ = F[(dist > 1.3*re) & (dist < 3*re)]; a3 = np.linalg.norm(np.cross(P[n_[:, 1]]-P[n_[:, 0]], P[n_[:, 2]]-P[n_[:, 0]]), axis=1); du, dv = uv[n_[:, 1]]-uv[n_[:, 0]], uv[n_[:, 2]]-uv[n_[:, 0]]; dens = np.sqrt(np.median(abs(du[:, 0]*dv[:, 1]-du[:, 1]*dv[:, 0])/np.maximum(a3, 1e-12)))      # uv units per metre of body skin
    B5 = ndi.uniform_filter(I, (5, 5, 1)); D = ndi.distance_transform_edt(np.pad(M, 1))[1:-1, 1:-1]; C_ = np.argwhere(D >= min(16, .8*D.max())); C_ = C_[np.random.default_rng(0).permutation(len(C_))[:1500]]; best = (1e9,)
    for y, x in C_:      # most even square: no spot, line or gradient, colour close to the skin round the eye
        h = int(min(D[y, x], 40)*.66); q = B5[y-h:y+h+1, x-h:x+h+1].reshape(-1, 3); mu = q.mean(0); lo = np.array([q[(np.arange(len(q)) % (2*h+1) < h) == e].mean(0) for e in (True, False)]+[q[:len(q)//2].mean(0), q[len(q)//2:].mean(0)]); c = (np.linalg.norm(q-mu, axis=1).max()+3*np.linalg.norm(lo-mu, axis=1).max()+.7*np.linalg.norm(mu-lum_ref))*max(1, 130/max(lum_ref.mean(), 1))-.25*h
        if c < best[0]: best = (c, y, x, h, mu)
    _, y, x, h, mu = best
    print('  patch px', round(2*h*k), 'colour', mu.round(), 'ref', np.round(lum_ref)); return np.array([x, y])/S, h/S, dens


def run(src, dst, work):
    G = GlbRig(src); g, b = read(src); b = bytearray(b); ix = {n: i for i, n in enumerate(G.jnames)}; h = ix['head']; meta = json.load(open(work/'face_meta.json'))['eyes']; rims = np.load(work/'face_rims.npz')
    mats = g['materials'][g['meshes'][0]['primitives'][0]['material']]; im = g['images'][g['textures'][mats['pbrMetallicRoughness']['baseColorTexture']['index']]['source']]; v = g['bufferViews'][im['bufferView']]; o = v.get('byteOffset', 0)
    img = np.asarray(Image.open(io.BytesIO(bytes(b[o:o+v['byteLength']]))).convert('RGB')); eye = {}; proxy = None
    clips = [a['name'] for a in g['animations']]; full = {}
    for s in 'LR':
        e = meta[s]; r, u = np.array(e['lid_axis_right'], float), np.array(e['lid_up'], float); w = np.array(e['lid_fwd'], float); C = np.linalg.inv(G.ibm[ix['eye_'+s]])[:3, 3]
        key = max((k for k in rims.files if k.startswith('eye_'+s)), key=lambda k: len(rims[k])); R = rims[key]-np.array(e['center'])
        sliver = np.ptp(np.arcsin(np.clip(R@r/np.linalg.norm(R, axis=1), -1, 1))) < 1.; pts = []
        if sliver:      # prebuilt eye hole: the stored rim is only a piece, measure the opening on the mesh
            m0 = next(m for k, m in G.meshes.items() if k.endswith('_Proxy')); P0, F0 = m0['P']-C, m0['F']; d0 = m0['J'][np.arange(len(P0)), m0['W'].argmax(1)]; rb = np.linalg.norm(P0[d0 == ix['eye_'+s]], axis=1).max(); own = [i for i, n in enumerate(G.jnames) if n.startswith(('eye_', 'eyelid_'))]
            Fk = F0[~np.isin(d0, own)[F0].any(1) & (np.linalg.norm(P0[F0].mean(1), axis=1) < 1.8*rb)]
            for ph in np.arange(0, 2*np.pi, np.pi/60):
                th_ = np.arange(.25, 1.5, .02); D_ = np.cos(th_)[:, None]*w+np.sin(th_)[:, None]*(np.cos(ph)*r+np.sin(ph)*u); hit = ray_r(D_, P0, Fk); k = np.flatnonzero(np.isfinite(hit) & (hit > 1.07*rb) & (hit < 1.6*rb))
                if len(k): pts.append((th_[k[0]], ph, hit[k[0]]))
        else:      # stored cut rim as an outer envelope round the lid axis (the cut line folds over itself at the corners)
            hr = np.linalg.norm(R, axis=1); tr = np.arccos(np.clip(R@w/hr, -1, 1)); pr_ = np.arctan2(R@u, R@r)
            for ph in np.arange(0, 2*np.pi, np.pi/60):
                k = np.flatnonzero(np.cos(pr_-ph) > np.cos(np.pi/45))
                if len(k): k = k[tr[k].argmax()]; pts.append((tr[k], ph, hr[k]))
        if pts:
            t_, p_, h_ = np.array(pts).T; t_, h_ = (ndi.gaussian_filter1d(ndi.median_filter(x, 9, mode='wrap'), 1.5, mode='wrap') for x in (t_, h_))
            R = (np.cos(t_)[:, None]*w+np.sin(t_)[:, None]*(np.cos(p_)[:, None]*r+np.sin(p_)[:, None]*u))*h_[:, None]; print(' ', s, 'opening', 'measured' if sliver else 'stored rim', len(R))
        eye[s] = dict(r=r, u=u, w=w, C=C, R=R, rr=np.linalg.norm(R, axis=1), a=np.arctan2(R@u, R@w), g=np.arcsin(np.clip(R@r/np.linalg.norm(R, axis=1), -1, 1)))
        for l in ('upper', 'lower'):
            i = ix[f'eyelid_{l}_{s}']; full[i] = max((turn(G, 'sleep', t, i, h, r) for t in (.5, 1.5, 2.5)), key=abs)
    # clips: nearly closed -> closed
    for a in g['animations']:
        for ch in a['channels']:
            n = ch['target'].get('node'); i = G.joints.index(n) if n in G.joints else -1
            if i not in full or ch['target']['path'] != 'rotation': continue
            ac = a['samplers'][ch['sampler']]['output']; Q = acc(g, b, ac).copy(); rest = np.array(g['nodes'][n].get('rotation', [0, 0, 0, 1]), float); Ri = qmat(rest); th = []; ax = None
            for q in Q: D = Ri.T@qmat(q.astype(float)); vv = np.array([D[2, 1]-D[1, 2], D[0, 2]-D[2, 0], D[1, 0]-D[0, 1]])/2; th.append((np.linalg.norm(vv), np.trace(D), vv))
            ang = np.array([np.arctan2(x[0], (x[1]-1)/2) for x in th]); pk = ang.max(); k = abs(full[i])/max(pk, 1e-9)
            if not .75 <= 1/k < .999: continue
            for j, (x, vv) in enumerate(zip(ang, [t[2] for t in th])):
                if x < 1e-4: continue
                m = Ri@rodr(vv/np.linalg.norm(vv), x*k); tr = np.trace(m); qn = np.array([m[2, 1]-m[1, 2], m[0, 2]-m[2, 0], m[1, 0]-m[0, 1], 1+tr]); qn /= np.linalg.norm(qn); Q[j] = qn if qn@Q[j] >= 0 else -qn
            aa = g['accessors'][ac]; oo = g['bufferViews'][aa['bufferView']].get('byteOffset', 0)+aa.get('byteOffset', 0); b[oo:oo+Q.nbytes] = Q.astype(np.float32).tobytes(); print(' ', a['name'], G.jnames[i], 'closing x', round(k, 2))
    lidj = [i for i, n in enumerate(G.jnames) if n.startswith('eyelid_')]; eyej = [ix['eye_L'], ix['eye_R']]
    uvp = None; swap = {}; tex = img.copy(); prof = {}
    for lv, me in enumerate(g['meshes']):
        pr = me['primitives'][0]; at = pr['attributes']; A = {k: acc(g, b, i).copy() for k, i in at.items()}; F = acc(g, b, pr['indices']).reshape(-1, 3).astype(np.int64); P = A['POSITION'].astype(float); dom = A['JOINTS_0'][np.arange(len(P)), A['WEIGHTS_0'].argmax(1)]
        for s in 'LR':      # eyeball texels: the bake left dark dashes where the socket shaded the ball
            gz = np.array(meta[s]['gaze'], float); ir, pu = meta[s]['iris_rad'], meta[s]['pupil_rad']; Fb = F[(dom[F] == ix['eye_'+s]).all(1)]; Nx = img.shape[0]; px, an = [], []
            for t in Fb:
                q = A['TEXCOORD_0'][t].astype(float)*Nx-.5; lo, hi = np.floor(q.min(0)-1.5).astype(int), np.ceil(q.max(0)+1.5).astype(int); X_, Y_ = np.meshgrid(np.arange(lo[0], hi[0]+1), np.arange(lo[1], hi[1]+1)); Mx = np.array([[*q[0], 1], [*q[1], 1], [*q[2], 1]]).T
                if abs(np.linalg.det(Mx)) < 1e-6 or X_.size > 40000: continue
                B_ = np.linalg.solve(Mx, np.stack([X_.ravel(), Y_.ravel(), np.ones(X_.size)])); hgt = abs(np.linalg.det(Mx))/np.linalg.norm(q[[1, 2, 0]]-q[[2, 0, 1]], axis=1); k = (B_ > -1.5/hgt[:, None]).all(0)
                d = B_[:, k].T@(P[t]-eye[s]['C']); an.append(d/np.linalg.norm(d, axis=1, keepdims=True)); px.append(np.stack([Y_.ravel()[k], X_.ravel()[k]], 1) % Nx)
            px, an = np.concatenate(px), np.concatenate(an); c = img[px[:, 0], px[:, 1]].astype(float); lum = c.sum(1); dirs = an
            for _ in range(4):      # painted pupil centre and radius, not the nominal ones
                an = np.arccos(np.clip(dirs@gz, -1, 1)); k = (lum < 130) & (an < pu+.12); gz = dirs[k].mean(0); gz /= np.linalg.norm(gz)
            an = np.arccos(np.clip(dirs@gz, -1, 1)); bi = np.minimum(an/.04, 79).astype(int)
            if s not in prof:
                w_ = c[(an > ir+.16) & (an < ir+.45)]; w_ = w_[np.argsort(w_.sum(1))][int(len(w_)*.6)]; T_ = np.zeros((80, 3))
                for b_ in range(80):
                    k = bi == b_; T_[b_] = w_ if b_*.04 > ir+.12 or not k.any() else c[k][np.argsort(lum[k])][int(k.sum()*.6)]
                prof[s] = T_
            T_ = prof[s][bi]; k = ((an > pu+.22) & (lum < .45*T_.sum(1)) & (np.ptp(c, axis=1) < 45)) | ((an > ir+.16) & (lum < .8*T_.sum(1)) & (np.ptp(c, axis=1) < 45)); tex[px[k, 0], px[k, 1]] = T_[k]
        isl = np.isin(dom, lidj); lidt = isl[F].all(1); body = ~np.isin(dom, lidj+eyej)[F].any(1)
        ball = {s: np.linalg.norm(P[dom == ix['eye_'+s]]-eye[s]['C'], axis=1).max() for s in 'LR'}
        if uvp is None:
            re = max(ball.values()); cen = P[F[body]].mean(1); dd = np.min([np.linalg.norm(cen-eye[s]['C'], axis=1) for s in 'LR'], axis=0); q = F[body][(dd > 1.3*re) & (dd < 1.8*re)]; uvc = A['TEXCOORD_0'][q].mean(1) % 1; N = img.shape[0]
            ref = np.median(img[(uvc[:, 1]*N).astype(int), (uvc[:, 0]*N).astype(int)].astype(float), 0); fb = F[body]; wd = np.unique(np.round(P/1e-6).astype(np.int64), axis=0, return_inverse=True)[1].ravel()[fb]; lb = connected_components(sparse.coo_matrix((np.ones(2*len(wd)), (np.r_[wd[:, 0], wd[:, 1]], np.r_[wd[:, 1], wd[:, 2]])), (wd.max()+1,)*2))[1][wd[:, 0]]; main = lb == np.bincount(lb).argmax()      # skin only: no socket cuff, gums or mouth lining
            uvp = patch(img, A['TEXCOORD_0'] % 1, fb[main], cen[main], [eye[s]['C'] for s in 'LR'], re, ref, P); dark = {}
            for s in 'LR': k = np.flatnonzero(dom == ix['eye_'+s]); uu = A['TEXCOORD_0'][k] % 1; dark[s] = A['TEXCOORD_0'][k[img[(uu[:, 1]*N).astype(int) % N, (uu[:, 0]*N).astype(int) % N].astype(int).sum(1).argmin()]]
        newF = [F[~lidt]]; add = {k: [] for k in A}; n0 = len(P); lvn = min(lv, 3)
        for s in 'LR':
            E = eye[s]; re = ball[s]; base = re*1.055; a_, g_, rr = E['a'], E['g'], E['rr']; near = P-E['C']; rc_ = np.linalg.norm(P[F].mean(1)-E['C'], axis=1); bt = F[body & (rc_ < 2.6*re) & (rc_ > 1.09*re)]
            edge_u = 0; Rm = np.stack([a_*np.cos(g_), g_], 1); poly = shapely.Polygon(Rm).buffer(0)
            def fr(al, gg):      # radius of the closed lid along a direction
                X = np.stack([al*np.cos(gg), gg], 1); d2 = ((X[:, None]-Rm[None])**2).sum(2); dn = np.sqrt(d2.min(1)); wt = 1/(d2+1e-5)**2; rav = (wt*rr).sum(1)/wt.sum(1); inside = shapely.contains_xy(poly, X[:, 0], X[:, 1])
                # 7 % proud of the cut rim: the lid meets the skin on the clean slope above the ragged painted edge
                return np.where(inside, base+(np.maximum(rav+.07*re, base*.985)-base)*np.exp(-(dn/(.32+1.2*np.maximum(rav/re-1.12, 0)))**2), rav+.07*re-.12*dn*re), inside
            # socket cuff inside the opening that stands a little proud of the closed lid sinks below it (skin folds, much higher, stay)
            q = np.flatnonzero((dom == h) & (np.linalg.norm(near, axis=1) < 1.5*re) & (near@E['w'] > 0)); nq = np.linalg.norm(near[q], axis=1); rl, inn_ = fr(np.arctan2(near[q]@E['u'], near[q]@E['w']), np.arcsin(near[q]@E['r']/nq)); lim = np.maximum(rl-.05*re, re*1.004); k = inn_ & (nq > lim) & (nq < rl+.06*re)
            A['POSITION'][q[k]] = E['C']+near[q[k]]*(lim[k]/nq[k])[:, None]
            # skin-coloured backing ring outside the opening, rigid to the head: closes the see-through gaps at the eye corners
            nb = {0: 65, 1: 33, 2: 17, 3: 9}[lvn]; mc = np.array([(Rm[:, 0].max()+Rm[:, 0].min())/2, (Rm[:, 1].max()+Rm[:, 1].min())/2]); ph = np.linspace(0, 2*np.pi, nb); pr_ = np.arctan2(Rm[:, 1]-mc[1], Rm[:, 0]-mc[0]); rd = np.linalg.norm(Rm-mc, axis=1)
            rim_ = np.array([rd[abs(np.angle(np.exp(1j*(pr_-x)))) < .2].max() if (abs(np.angle(np.exp(1j*(pr_-x)))) < .2).any() else np.nan for x in ph]); assert np.isfinite(rim_).any(); rim_ = np.interp(ph, ph[np.isfinite(rim_)], rim_[np.isfinite(rim_)]); rim_ = ndi.gaussian_filter1d(rim_[:-1], nb/64, mode='wrap'); rim_ = np.r_[rim_, rim_[0]]
            off = np.linspace(.03, .5, 5); X_ = mc+(rim_[None]+off[:, None])[..., None]*np.stack([np.cos(ph), np.sin(ph)], 1)[None]; gb = np.clip(X_[..., 1], -1.45, 1.45); ab = X_[..., 0]/np.cos(gb); Db = np.cos(gb)[..., None]*(np.cos(ab)[..., None]*E['w']+np.sin(ab)[..., None]*E['u'])+np.sin(gb)[..., None]*E['r']; db = Db.reshape(-1, 3)
            d2 = ((X_.reshape(-1, 2)[:, None]-Rm[None])**2).sum(2); wt = 1/(d2+1e-5)**2; rb = (wt*rr).sum(1)/wt.sum(1)-.02*re; sk = ray_r(db, near, bt); rb = np.maximum(np.minimum(rb, np.where(np.isfinite(sk), sk-.05*re, np.inf)), 1.015*re); Vb = E['C']+db*rb[:, None]
            q = np.arange(5*nb).reshape(5, nb); f = np.r_[np.stack([q[:-1, :-1], q[:-1, 1:], q[1:, 1:]], -1).reshape(-1, 3), np.stack([q[:-1, :-1], q[1:, 1:], q[1:, :-1]], -1).reshape(-1, 3)]; fn = np.cross(Vb[f[:, 1]]-Vb[f[:, 0]], Vb[f[:, 2]]-Vb[f[:, 0]]); f = f[:, ::-1] if (fn*db[f[:, 0]]).sum() < 0 else f
            c0, hs, dens = uvp; tr_ = lambda x: 1-abs(x % 2-1); ub = np.stack([np.tile(tr_(np.arange(nb)*(8/(nb-1))), (5, 1)), np.tile((np.arange(5) % 2)[:, None], (1, nb))], 2); J = np.zeros((5*nb, 4), A['JOINTS_0'].dtype); J[:, 0] = h; Wt = np.zeros((5*nb, 4), np.float32); Wt[:, 0] = 1
            for kk, v_ in dict(POSITION=Vb, NORMAL=db, TEXCOORD_0=(c0+hs*(2*ub-1)).reshape(-1, 2), JOINTS_0=J, WEIGHTS_0=Wt).items(): add[kk].append(v_)
            newF.append(f+n0); n0 += 5*nb
            for l, sg in (('upper', 1), ('lower', -1)):
                i = ix[f'eyelid_{l}_{s}']; th = full[i]; open_edge = (a_.max()+.06) if sg > 0 else (a_.min()-.06)
                dirv = lambda al, ga: np.cos(ga)[..., None]*(np.cos(al)[..., None]*E['w']+np.sin(al)[..., None]*E['u'])+np.sin(ga)[..., None]*E['r']
                probe = rodr(E['r'], th)@dirv(np.array([open_edge]), np.zeros(1))[0]; edge = np.arctan2(probe@E['u'], probe@E['w']); shift = open_edge-edge      # closed alpha + shift = open alpha
                ga = np.linspace(g_.min()-.22, g_.max()+.22, NC[lvn]); top = []
                for x in ga:      # outer end of each column: just past the rim
                    k = abs(g_-np.clip(x, g_.min(), g_.max())) < .06; m = (a_[k].max() if sg > 0 else a_[k].min()); top.append(max(sg*(m-edge), .10)+.22)
                nR = NR[lvn]; top = ndi.gaussian_filter1d(np.array(top), 1.2*NC[lvn]/25, mode='nearest'); t = np.linspace(0, 1, NR[lvn]); al = edge+sg*t[:, None]*top[None]; gg = np.tile(ga, (len(t), 1))
                r, inside = fr(al.ravel(), gg.ravel()); e = np.abs(al.ravel()-edge); r = ndi.gaussian_filter(r.reshape(al.shape), (.08*nR, .035*NC[lvn]), mode='nearest').ravel()
                tt = np.tile(t[:, None], (1, len(ga))).ravel(); gn = (gg.ravel()-ga.mean())/(np.ptp(ga)/2); fade = np.clip(1-gn**4, 0, 1)      # skin folds follow the lid margin and die out at the corners
                wave = lambda c, w: np.exp(-((tt-c-.05*gn**2-.012*np.sin(5*gn+7*c))/w)**2); folds = ((.24, .024, .008), (.40, .026, .018), (.54, .03, .011)) if sg > 0 else ((.32, .03, .008), (.50, .034, .011))
                r += inside*re*fade*sum(d*(1.1*wave(c+.055, w*1.5)-wave(c, w)) for c, w, d in folds) + .022*re*np.exp(-(e/.07)**2)      # and a thick rounded margin
                if sg > 0: edge_u = edge
                else: r = np.maximum(r-.045*re*np.exp(-(e/(abs(edge-edge_u)+.10))**6), re*1.02)      # the lower lid slides under the upper one
                D_open = dirv(al.ravel()+shift, gg.ravel()); sk = ray_r(D_open, near, bt); cap = np.where(np.isfinite(sk), sk-.03*re, np.inf); cut = r > cap; dent = ndi.gaussian_filter(ndi.maximum_filter(np.maximum(r-cap, 0).reshape(al.shape), (3, 5)), (1, 2)*np.array(nR/14)).ravel(); r2 = np.maximum(r-dent, re*1.012)
                if lv == 0: print(' ', s, l, 'full deg', round(np.degrees(th)), 'capped', int(cut.sum()), 'of', len(r), 'max cut mm', round(float((r-r2).max()*1000), 1), 'overlap ok')
                V = (E['C']+D_open*r2[:, None]).reshape(len(t), len(ga), 3); nr, nc = V.shape[:2]
                S_ = np.stack([np.gradient(V, axis=1), np.gradient(V, axis=0)]); Nn = np.cross(S_[0], S_[1]); Nn *= np.sign((Nn*(V-E['C'])).sum(2, keepdims=True)); Nn /= np.linalg.norm(Nn, axis=2, keepdims=True)+1e-12
                c0, hs, dens = uvp; lx = np.linalg.norm(np.diff(V[nr//3], axis=0), axis=1).sum(); ly = np.linalg.norm(np.diff(V[:, nc//2], axis=0), axis=1).sum()
                def fold(n, length):      # mirrored tiling with the same scale size as the body; whole vertices on the mirror lines
                    k = min((q for q in range(1, n) if (n-1) % q == 0 and (n-1)//q >= 2), key=lambda q: abs(np.log(q/(length*dens/(2*hs))))); return 1-abs((np.arange(n)*k/(n-1)) % 2-1)
                UV = np.stack([np.tile(c0[0]+hs*(2*fold(nc, lx)-1), (nr, 1)), np.tile((c0[1]+hs*(2*fold(nr, ly)-1))[:, None], (1, nc))], 2)
                # lash line: edge strip + short tuck behind it, one dark texel
                back = E['C']+(V[0]-E['C'])*(1-.035); inn = E['C']+(V[1]-E['C'])*(1-.05); lip = V[0]+(V[1]-V[0])*(.25 if nr > 9 else .06)+Nn[0]*.004*re
                strip = np.stack([lip, V[0]-Nn[0]*.002*re, back, inn]); sn = np.stack([Nn[0]]*4)
                for vv, nn, uu in ((V, Nn, UV), (strip, sn, np.tile(dark[s], (4, nc, 1)))):
                    m, c = vv.shape[:2]; q = np.arange(m*c).reshape(m, c); f = np.r_[np.stack([q[:-1, :-1], q[:-1, 1:], q[1:, 1:]], -1).reshape(-1, 3), np.stack([q[:-1, :-1], q[1:, 1:], q[1:, :-1]], -1).reshape(-1, 3)]; pv = vv.reshape(-1, 3); fn = np.cross(pv[f[:, 1]]-pv[f[:, 0]], pv[f[:, 2]]-pv[f[:, 0]])
                    if (fn*nn.reshape(-1, 3)[f[:, 0]]).sum() < 0: f = f[:, ::-1]
                    k = len(pv); newF.append(f+n0); n0 += k; J = np.zeros((k, 4), A['JOINTS_0'].dtype); J[:, 0] = i; Wt = np.zeros((k, 4), np.float32); Wt[:, 0] = 1
                    val = dict(POSITION=pv, NORMAL=nn.reshape(-1, 3), TEXCOORD_0=uu.reshape(-1, 2), JOINTS_0=J, WEIGHTS_0=Wt)
                    for kk in A:
                        assert kk in val, kk; add[kk].append(val[kk])
        F = np.concatenate(newF); used = np.zeros(n0, bool); used[F] = True; rm = np.cumsum(used)-1; it = acc(g, b, pr['indices']).dtype; assert used.sum() <= np.iinfo(it).max
        for k, i in at.items(): swap[i] = np.concatenate([A[k]]+[x.astype(A[k].dtype) for x in add[k]])[used]
        swap[pr['indices']] = rm[F].ravel().astype(it); print(me['name'], 'lid tris', int(lidt.sum()), '->', len(F)-int((~lidt).sum()))
    assert im['mimeType'] == 'image/png', im; bio = io.BytesIO(); Image.fromarray(tex).save(bio, 'PNG'); b += b'\0'*(-len(b) % 4); g['bufferViews'][im['bufferView']] = dict(buffer=0, byteOffset=len(b), byteLength=bio.tell()); b += bio.getvalue(); print('eye texels repaired', int((tex != img).any(2).sum()))
    write(dst, g, replace(g, b, swap))


if __name__ == '__main__': run(sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3]))
