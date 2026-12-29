"""Put the wing finger bones of a finished dragon onto the visible struts and bind every strut rigidly to its own chain. Bone names and hierarchy, mesh, textures and all other bones stay.
input: struts/<species>.json = {"back": {"S1": [[x,y,z]..]..}, "front": {..}} centre lines of the raised struts of the LEFT wing, wrist to tip, on the surface;
S<k> belongs to finger k (a second strut that ends at the same tip is S<k>b); a strut in "loose" {"panel": "S5"} has no finger. The bones lie on the back struts, half way through the wing.
clips: every finger bone keeps the turn it had against its old rest pose, so flaps and folds stay the same motion but carry the real struts.
usage: py strut_rig.py <in.glb> <out.glb> <struts.json>"""
import sys, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from strut_overlay import *
from mh_common import read, write, add_acc
from rigposes import between
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Q
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.sparse.csgraph import connected_components
from scipy.ndimage import gaussian_filter1d
KNUCKLE, JOINT, HALF = .035, .07, .0085       # share of the model size: hand->finger blend, blend length at a joint, half width of a strut that moves rigidly
arc = lambda L: np.r_[0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]
smooth = lambda x: (lambda t: t*t*(3-2*t))(np.clip(x, 0, 1))
gaussian1 = lambda x: gaussian_filter1d(x, 1.5, mode='nearest')


def near(L, X):
    """(distance, arc length) of points to a polyline"""
    a, d = L[:-1], np.diff(L, axis=0); s = arc(L); D = np.full(len(X), 9.); S = np.zeros(len(X))
    for i in range(len(a)):
        t = np.clip((X-a[i]) @ d[i]/(d[i] @ d[i]+1e-12), 0, 1); e = np.linalg.norm(X-a[i]-t[:, None]*d[i], axis=1); b = e < D; D[b] = e[b]; S[b] = s[i]+t[b]*(s[i+1]-s[i])
    return D, S


def joints(L):
    """arc lengths of the 3 joints: the first where the strut leaves the hand, the others where straight bones miss the curve least"""
    s = arc(L); g = np.linspace(0, s[-1], 80); C = np.stack([np.interp(g, s, L[:, i]) for i in range(3)], 1); best = (9, 0, 0); a = 4
    for i in range(18, 50):
        for j in range(i+14, 68):
            e = max(near(C[[p, q]], C[p:q+1])[0].max() for p, q in((a, i), (i, j), (j, 79)))
            if e < best[0]: best = e, i, j
    return g[[a, best[1], best[2]]], C[[a, best[1], best[2], 79]], best[0]


def rig(src, dst, lines):
    V = View(src); G, P = V.G, V.P; size = V.size; g, b = read(src); b = bytearray(b); T = json.load(open(lines)); H = P.H.copy(); R = P.rest[:, :3, :3].copy(); m = V.m; X = m['P']; ix = P.ix; info = {}; K = max(int(n.split('_')[2]) for n in P.n if n.startswith('wing_finger_')); FK = range(1, K+1)
    prim = lambda k: g['meshes'][G.nodes[G.meshes[k]['node']]['mesh']]['primitives'][0]; nrm = {k: acc(g, bytes(b), prim(k)['attributes']['NORMAL']).astype(float) for k in G.meshes}
    W0 = np.zeros((len(X), len(P.n))); np.add.at(W0, (np.arange(len(X))[:, None], m['J']), m['W']); W1 = W0.copy()
    wid = np.unique(X.round(6), axis=0, return_inverse=True)[1].ravel(); nw = wid.max()+1; ew = wid[np.concatenate([m['F'][:, [0, 1]], m['F'][:, [1, 2]], m['F'][:, [2, 0]]])]; ew = np.unique(np.sort(ew[ew[:, 0] != ew[:, 1]], 1), axis=0); Xw = np.zeros((nw, 3)); Xw[wid] = X; w = 1/(np.linalg.norm(Xw[ew[:, 0]]-Xw[ew[:, 1]], axis=1)+1e-5)
    sym = lambda v: coo_matrix((np.r_[v, v], (np.r_[ew[:, 0], ew[:, 1]], np.r_[ew[:, 1], ew[:, 0]])), (nw, nw)).tocsr(); A = sym(w); deg = np.asarray(A.sum(1)).ravel(); Lp = (diags(deg)-A).tocsr(); Nw = np.zeros((nw, 3)); np.add.at(Nw, wid, nrm[V.key])
    for _ in range(6): Nw = .5*Nw/np.maximum(np.linalg.norm(Nw, axis=1, keepdims=True), 1e-9)+.5*(A @ Nw)/deg[:, None]           # the steep side of a strut belongs to the face it stands on
    for q, mx in (('L', 1), ('R', -1)):
        S = {(f, n): np.array(L)*[mx, 1, 1] for f in('back', 'front') for n, L in T[f].items()}; c, z, _ = plane(V, q); bn = lambda n: ix[f'{n}_{q}']
        dom = np.array(P.n)[m['J'][np.arange(len(X)), m['W'].argmax(1)]]; fan = np.array([n.startswith(('wing_finger', 'wing_membrane', 'wing_hand', 'wing_forearm')) and n[-1] == q for n in dom]); zz = X @ z
        flat = lambda A: np.asarray(A)-np.outer(np.asarray(A) @ z, z); isfront = (Nw @ z > 0)[wid]; tf, tb = [cKDTree(flat(X[fan & s])) for s in(isfront, ~isfront)]; hf, hb = zz[fan & isfront], zz[fan & ~isfront]
        def mid(L): f = flat(L); return f+np.outer((hf[tf.query(f)[1]]+hb[tb.query(f)[1]])/2, z)
        jt = {}; tips = g['asset'].setdefault('extras', {}).setdefault('strut_tips', {})
        for f in FK:
            L = mid(S['back', f'S{f}']); L = np.stack([gaussian1(L[:, i]) for i in range(3)], 1); a, C, e = joints(L); jt[f] = a; tips[f'{f}{q}'] = C[3].round(5).tolist(); info[f'{f}{q}'] = round(e/size*100, 2)
            for j in range(3):
                i = bn(f'wing_finger_{f}_0{j+1}'); old = (P.H[bn(f'wing_finger_{f}_0{j+2}')]-P.H[i]) if j < 2 else P.H[i]-P.H[P.par[i]]; r = between(old, C[j+1]-C[j]); H[i] = C[j]; R[i] = r @ P.rest[i, :3, :3]
        for k in FK[1:]:                                                       # helper bones without weight: middle of the panel, or on the loose strut
            A, B = mid(S['back', f'S{k-1}']), mid(S['back', f'S{k}']); lo = T.get('loose', {}).get(str(k)); at = lambda L, t: np.array([np.interp(t*arc(L)[-1], arc(L), L[:, i]) for i in range(3)])
            pts = [mid(at(S['back', lo], t)[None])[0] for t in (.15, .9)] if lo else [mid((at(A, t)+at(B, t))[None]/2)[0] for t in (.3, .62)]
            i, j = bn(f'wing_membrane_{k}_01'), bn(f'wing_membrane_{k}_02'); r = between(P.H[j]-P.H[i], pts[1]-pts[0]); H[i], H[j] = pts; R[i], R[j] = r @ P.rest[i, :3, :3], r @ P.rest[j, :3, :3]
        # weights: struts rigid, everything between them blends harmonically over the surface
        F = [bn(f'wing_finger_{f}_0{j}') for f in FK for j in(1, 2, 3)]; MB = [bn(f'wing_membrane_{k}_0{j}') for k in FK[1:] for j in(1, 2)]; hand = bn('wing_hand')
        for k in FK[1:]:
            for j in (1, 2):                                                    # what stays bound the old way loses its helper bones
                i = bn(f'wing_membrane_{k}_0{j}'); w = W1[:, i].copy(); W1[:, bn(f'wing_finger_{k-1}_0{j}')] += w/2; W1[:, bn(f'wing_finger_{k}_0{j}')] += w/2; W1[:, i] = 0
        region = W0[:, F+MB+[hand]].sum(1) > .98; wr = P.H[hand]; Xf = flat(X); fixed = np.zeros(len(X), bool); target = np.zeros((len(X), len(P.n))); best = np.full(len(X), 9.); own = np.zeros(len(X), int)
        for (face, n), L in S.items():
            if n in T.get('loose', {}).values(): continue
            on = region & (isfront if face == 'front' else ~isfront); Lf = flat(L); d, s = near(Lf, Xf[on]); l = arc(Lf)[-1]; hw = max(HALF*size, .95*T.get('half', {}).get(face+':'+n, 0))*np.clip((l-s)/(.18*l)+.25, .25, 1); I = np.flatnonzero(on); ok = (d < hw) & (d < best[I]); I = I[ok]; best[I] = d[ok]; own[I] = int(n[1]); fixed[I] = True
        for f in FK:                                                           # loose crumbs of a strut would stand up as spikes when the wing folds
            for on in (isfront, ~isfront):
                k = np.zeros(nw, bool); k[wid[(own == f) & on]] = True; ke = ew[k[ew].all(1)]; lab = connected_components(coo_matrix((np.ones(len(ke)), (ke[:, 0], ke[:, 1])), (nw, nw)), False)[1]; c_ = np.bincount(lab[k], minlength=lab.max()+1); crumb = (own == f) & on & (c_[lab[wid]] < .1*max(c_.max(), 1)); own[crumb] = 0; fixed[crumb] = False
        for f in FK:
            I = np.flatnonzero(own == f); s = near(flat(mid(S['back', f'S{f}'])), Xf[I])[1]; a = jt[f]; J = JOINT*size/2; h = smooth((s-a[0]+KNUCKLE*size/2)/(KNUCKLE*size)); u, v = smooth((s-a[1]+J)/(2*J)), smooth((s-a[2]+J)/(2*J))
            target[I, hand] = 1-h; target[I, bn(f'wing_finger_{f}_01')] = h*(1-u); target[I, bn(f'wing_finger_{f}_02')] = h*u*(1-v); target[I, bn(f'wing_finger_{f}_03')] = h*u*v
        nh = region & ~fixed & (np.linalg.norm(X-wr, axis=1) < .03*size); target[nh, hand] = 1; keep = ~region; target[keep] = W1[keep]; fixed |= nh | keep
        fx = np.zeros(nw, bool); fx[wid[fixed]] = True; tg = np.zeros((nw, len(P.n))); tg[wid[fixed]] = target[fixed]; use = np.unique(wid[region]); fr = use[~fx[use]]; fi = np.flatnonzero(fx); ch = np.flatnonzero(tg.any(0)); LF = Lp[fr]; lu = splu((LF[:, fr]+1e-9*diags(np.ones(len(fr)))).tocsc()); tg[np.ix_(fr, ch)] = lu.solve(-(LF[:, fi] @ tg[np.ix_(fi, ch)]))
        bad = region & (tg.sum(1)[wid] < .5)                                   # pieces that hang on nothing (loose scales, spikes): each follows the nearest skin as one stiff part
        if bad.any():
            lab = connected_components(coo_matrix((np.ones(len(ew)), (ew[:, 0], ew[:, 1])), (nw, nw)), False)[1][wid]; good = np.flatnonzero(region & ~bad); gt = cKDTree(X[good])
            for c in np.unique(lab[bad]): I = np.flatnonzero(bad & (lab == c)); d, j = gt.query(X[I]); tg[wid[I]] = tg[wid[good[j[d.argmin()]]]]
            print(q, 'loose pieces', len(np.unique(lab[bad])), 'points', int(bad.sum()))
        W1[region] = tg[wid[region]]; print(q, 'rigid strut vertices', int((own > 0).sum()), 'blended', int((region & ~fixed).sum()))
    W1 = np.maximum(W1, 0); W1 /= W1.sum(1, keepdims=True); assert np.isfinite(W1).all(); chg = np.abs(W1-W0).max(1) > 1e-6
    def pack(W): J = np.argsort(-W, axis=1)[:, :4]; w = np.take_along_axis(W, J, 1); w /= w.sum(1, keepdims=True); return np.where(w > 0, J, 0), w
    tr = cKDTree(np.c_[X, nrm[V.key]*.03*size]); od = np.array([a.startswith(('wing_finger', 'wing_membrane', 'wing_hand', 'wing_forearm')) for a in P.n]); helper = [i for i, n in enumerate(P.n) if n.startswith('wing_membrane') and not n.startswith('wing_membrane_1_')]
    for k, mm in G.meshes.items():
        if k == V.key: J, w = pack(W1); c_ = chg
        else: d, i = tr.query(np.c_[mm['P'], nrm[k]*.03*size], k=4); v = 1/(d+1e-5*size); v /= v.sum(1, keepdims=True); J, w = pack((W1[i]*v[..., None]).sum(1)); c_ = np.isin(mm['J'], helper).any(1) | chg[i].any(1) & ((mm['W']*od[mm['J']]).sum(1) > .3)
        J = np.where(c_[:, None], J, mm['J']); w = np.where(c_[:, None], w, mm['W']); at = prim(k)['attributes']; at['JOINTS_0'] = add_acc(g, b, J.astype(np.uint16), 5123, 'VEC4'); at['WEIGHTS_0'] = add_acc(g, b, w.astype(np.float32), 5126, 'VEC4'); assert w[np.isin(J, helper)].sum() < 1e-3, k; print(k, 'vertices rebound', int(c_.sum()))
    # rest pose
    rest = P.rest.copy(); rest[:, :3, :3] = R; rest[:, :3, 3] = H; mv = [i for i in range(len(P.n)) if np.abs(rest[i]-P.rest[i]).max() > 1e-7]; oth = [i for i in range(len(P.n)) if i not in mv]
    ib = np.linalg.inv(rest); ib[oth] = G.ibm[oth]; g['skins'][0]['inverseBindMatrices'] = add_acc(g, b, ib.transpose(0, 2, 1).reshape(-1, 16).astype(np.float32), 5126, 'MAT4')
    for i in mv: M = np.linalg.inv(rest[P.par[i]]) @ rest[i]; nd = g['nodes'][G.joints[i]]; nd['translation'] = M[:3, 3].tolist(); nd['rotation'] = Q.from_matrix(M[:3, :3]).as_quat().tolist()
    # clips
    Rd = np.linalg.inv(P.rest[:, :3, :3])
    for an in g['animations']:
        ch = {(c['target']['node'], c['target']['path']): c for c in an['channels']}; tin = an['samplers'][ch[G.joints[ix['wing_finger_1_01_L']], 'rotation']['sampler']]['input']; ts = G._cacc(tin).ravel(); A = np.stack([P.clip(an['name'], float(t)) for t in ts]); B = A.copy()
        for i in mv: p = P.par[i]; B[:, i, :3, :3] = A[:, i, :3, :3] @ Rd[i] @ rest[i, :3, :3]; B[:, i, :3, 3] = B[:, p, :3, 3]+A[:, p, :3, :3] @ Rd[p] @ (H[i]-H[p])
        write_tracks(g, b, G, P, an, ch, tin, B, mv)
    pathlib.Path(dst).parent.mkdir(parents=True, exist_ok=True); write(dst, g, bytes(b))
    N = Poser(GlbRig(dst)); r = max(np.abs(skin(mm, N.rest @ N.G.ibm)-mm['P']).max() for mm in N.G.meshes.values()); assert r < 1e-5, r
    for a in G.anims: T_ = float(G.duration(a)); assert max(np.abs(N.clip(a, t)[oth]-P.clip(a, t)[oth]).max() for t in np.linspace(0, T_, 5)) < 1e-4, a
    print('bones moved', len(mv), '| straight bones miss the strut curve by at most (% of the size)', info)


def write_tracks(g, b, G, P, an, ch, tin, B, bones):
    """world matrices B (keys, bones, 4, 4) of these bones into the clip"""
    for i in bones:
        Z = np.linalg.inv(B[:, P.par[i]]) @ B[:, i]; sc = np.linalg.norm(Z[:, :3, :3], axis=1); q_ = Q.from_matrix(Z[:, :3, :3]/sc[:, None]).as_quat(); nn = G.joints[i]
        for j in range(1, len(q_)): q_[j] *= -1 if q_[j] @ q_[j-1] < 0 else 1
        for path, v, ty in (('rotation', q_, 'VEC4'), ('translation', Z[:, :3, 3], 'VEC3'), ('scale', sc, 'VEC3')):
            if path == 'translation' and np.abs(v-np.array(g['nodes'][nn].get('translation', [0, 0, 0]))).max() < 2e-6 or path == 'scale' and np.abs(v-1).max() < 1e-5:
                if (nn, path) in ch: an['channels'].remove(ch.pop((nn, path)))
                continue
            an['samplers'].append(dict(input=tin, output=add_acc(g, b, v.astype(np.float32), 5126, ty), interpolation='LINEAR')); s = len(an['samplers'])-1
            if (nn, path) in ch: ch[nn, path]['sampler'] = s
            else: ch[nn, path] = dict(sampler=s, target=dict(node=nn, path=path)); an['channels'].append(ch[nn, path])
    used = sorted({c['sampler'] for c in an['channels']}); an['samplers'] = [an['samplers'][k] for k in used]; [c.update(sampler=used.index(c['sampler'])) for c in an['channels']]


if __name__ == '__main__': rig(*sys.argv[1:4])
