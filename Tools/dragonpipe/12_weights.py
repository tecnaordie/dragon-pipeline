"""Skin weights (geodesic, max 4 influences) for every mesh of WORK/hero_face.glb.
Body: weld seams -> geodesic nearest-bone regions (Dijkstra over the surface, so the fused wing membrane and the
body do not bleed into each other) -> inverse-distance blend inside each bone family -> surface diffusion ->
jaw split along the mouth line -> local face / corrective / breathing influences -> top 4, normalised.
Parts: eyeballs rigid to eye_*, lids rigid to eyelid_*, socket cuffs and the lips of the lining copy the body
weights at the rim (no crack), teeth/gums rigid head or jaw, tongue along tongue_01..04.
Output: WORK/weights.npz (<mesh>__J uint16[n,4], <mesh>__W float32[n,4]), WORK/labels.npy, qa/weights.json"""
import sys, json, time, re, numpy as np
from mh_common import *
import scipy.sparse as sp, scipy.sparse.csgraph as cg
from scipy.spatial import cKDTree
t0 = time.time()
DIFF_IT = int(sys.argv[1]) if len(sys.argv) > 1 else 30
BONES = json.load(open(WORK / 'skeleton.json'))
names = [b['name'] for b in BONES]; NI = {n: i for i, n in enumerate(names)}; NB = len(names)
H = np.array([b['head'] for b in BONES]); T = np.array([b['tail'] for b in BONES])
par = [NI[b['parent']] if b['parent'] else -1 for b in BONES]; kind = [b['kind'] for b in BONES]
kids = [[] for _ in range(NB)]
for i, p_ in enumerate(par):
    if p_ >= 0: kids[p_].append(i)
FM = json.load(open(WORK / 'face_meta.json')); MC = np.load(WORK / 'mouth_curve.npz') if not CFG['mouth'].get('open') else None; FJ = np.load(WORK / 'face_jaw.npz')

def segdist(P, i):
    a, b = H[i], T[i]; ab = b - a; t = np.clip(((P - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
    return np.linalg.norm(P - (a + t[:, None] * ab), axis=1)

g, buf = read(WORK / 'hero_face.glb')
meshes = {n['name']: n for n in g['nodes'] if 'mesh' in n}
def prim(name): return g['meshes'][meshes[name]['mesh']]['primitives'][0]
def pos(name):
    P = acc(g, buf, prim(name)['attributes']['POSITION']).astype(np.float64)
    return P + np.array(meshes[name].get('translation', [0, 0, 0]))

# ---------------- body graph
P = pos(f'{NAME}_Body'); F = acc(g, buf, prim(f'{NAME}_Body')['indices']).reshape(-1, 3).astype(np.int64)
key = np.round(P * 1e6).astype(np.int64); uk, wid = np.unique(key, axis=0, return_inverse=True); wid = wid.ravel(); NV = len(uk)
Q = np.zeros((NV, 3)); Q[wid] = P
Fw = wid[F]; e = np.r_[Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]]; e = e[e[:, 0] != e[:, 1]]; e = np.unique(np.sort(e, 1), axis=0)
Le = np.linalg.norm(Q[e[:, 0]] - Q[e[:, 1]], axis=1) + 1e-9
G = sp.coo_matrix((np.r_[Le, Le], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(NV, NV)).tocsr()
print('welded', NV, 'edges', len(e), f'{time.time()-t0:.0f}s', flush=True)

# ---------------- seeds + geodesic regions
NOSEED = lambda n: kind[NI[n]] != 'seg' or n in ('jaw',) or n.startswith('tongue')
tree = cKDTree(Q); sv, sb = [], []
for i, n in enumerate(names):
    if NOSEED(n): continue
    Lb = np.linalg.norm(T[i] - H[i]); ns = max(3, int(Lb / 0.008))
    for t in np.linspace(0.08, 0.92, ns):
        s = H[i] + t * (T[i] - H[i]); d, j = tree.query(s, 12)
        keep = j[d <= d[0] * 1.15 + 0.002]; sv += list(keep); sb += [i] * len(keep)
sv = np.array(sv); sb = np.array(sb)
dd = np.array([segdist(Q[v:v + 1], b)[0] for v, b in zip(sv, sb)])
o = np.lexsort((dd, sv)); sv, sb = sv[o], sb[o]; first = np.r_[True, sv[1:] != sv[:-1]]; sv, sb = sv[first], sb[first]
dist, pred, src = cg.dijkstra(G, directed=False, indices=sv, min_only=True, return_predecessors=True)
lab = np.full(NV, -1); ok = np.isfinite(dist); lut = dict(zip(sv.tolist(), sb.tolist())); lab[ok] = np.array([lut[s] for s in src[ok]])
miss = np.flatnonzero(~ok)
if len(miss):
    cand = sorted(set(sb.tolist())); D = np.stack([segdist(Q[miss], c) for c in cand], 1); lab[miss] = np.array(cand)[D.argmin(1)]
# mane spikes over the shoulders belong to the neck, not to the wings / clavicles
wingish = np.isin(lab, [i for i, n in enumerate(names) if n.startswith(('wing_', 'clavicle', 'upperarm'))])
mane = wingish & (np.abs(Q[:, 0]) < 0.19) & (Q[:, 1] > 0.18) & (Q[:, 2] > -0.05)
ncand = [NI[n] for n in ('spine_03', 'neck_01', 'neck_02', 'neck_03', 'neck_04', 'neck_05', 'neck_06')]
if mane.any():
    Dn_ = np.stack([segdist(Q[mane], k) for k in ncand], 1)
    if CFG.get('mane_dist_rule'):      # adults: the wing-top hook curls in over the mane; only vertices farther than mane_dist_rule m from the forearm/hand/finger bones are mane
        wi_ = [i for i, n in enumerate(names) if n.startswith(('wing_forearm', 'wing_hand', 'wing_finger') + (('wing_upperarm', 'wing_root', 'wing_membrane') if CFG.get('mane_rule_all_wing') else ())) and kind[i] == 'seg']
        dw_ = np.min(np.stack([segdist(Q[mane], k) for k in wi_], 1), axis=1); keep_ = dw_ >= CFG['mane_dist_rule']      # config value = clearance (m) from the forearm/hand/finger bones
        mane_idx = np.flatnonzero(mane); mane = np.zeros_like(mane); mane[mane_idx[keep_]] = True; Dn_ = Dn_[keep_]
    lab[mane] = np.array(ncand)[Dn_.argmin(1)] if mane.any() else lab[mane]
if CFG.get('ear_frill_max'):      # the frill region can flood down the mane onto the shoulders: vertices farther than ear_frill_max m from their frill bone go to the nearest neck/wing bone
    for sd_ in 'LR':
        ef_ = NI['ear_frill_' + sd_]; sel_ = np.flatnonzero(lab == ef_)
        if len(sel_):
            far_ = sel_[segdist(Q[sel_], ef_) > CFG['ear_frill_max']]
            if len(far_):
                cd_ = ncand + [i for i, n in enumerate(names) if n.startswith(('wing_upperarm', 'wing_forearm', 'wing_hand', 'wing_finger')) and kind[i] == 'seg']
                lab[far_] = np.array(cd_)[np.stack([segdist(Q[far_], k) for k in cd_], 1).argmin(1)]
            print('ear_frill far relabelled', sd_, len(far_))
print('mane relabelled', int(mane.sum()))
print('regions done, unreachable', len(miss), f'{time.time()-t0:.0f}s', flush=True)

# ---------------- family blend
def fam(i):
    s = {i} | {k for k in kids[i] if kind[k] == 'seg'}
    if par[i] >= 0 and kind[par[i]] == 'seg': s.add(par[i])
    n = names[i]
    m = re.match(r'wing_membrane_(\d)_(\d\d)_([LR])', n)
    if m:
        gi, j, sd = int(m[1]), m[2], m[3]; fj = ['01'] if j == '01' else ['02', '03']
        if gi == 1: s |= {NI[f'wing_forearm_{sd}'], NI[f'wing_upperarm_{sd}']} | {NI[f'wing_finger_1_{k}_{sd}'] for k in fj}
        else: s |= {NI[f'wing_finger_{gi - 1}_{k}_{sd}'] for k in fj} | {NI[f'wing_finger_{gi}_{k}_{sd}'] for k in fj}
    m = re.match(r'wing_finger_(\d)_(\d\d)_([LR])', n)
    if m:
        gi, j, sd = int(m[1]), m[2], m[3]; mj = '01' if j == '01' else '02'
        s.add(NI[f'wing_membrane_{gi}_{mj}_{sd}'])
        if gi < FINGERS: s.add(NI[f'wing_membrane_{gi + 1}_{mj}_{sd}'])
    s.discard(NI['jaw']); s = {k for k in s if not names[k].startswith('tongue') and kind[k] == 'seg'}
    return sorted(s)
rows, cols, vals = [], [], []
for i in np.unique(lab):
    v = np.flatnonzero(lab == i); c = fam(i); D = np.stack([segdist(Q[v], k) for k in c], 1)
    w = 1.0 / (D + 0.006) ** 5; w /= w.sum(1, keepdims=True)
    for j, k in enumerate(c):
        keep = w[:, j] > 1e-3; rows.append(v[keep]); cols.append(np.full(keep.sum(), k)); vals.append(w[keep, j])
Wm = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(NV, NB))
A = G.copy(); A.data[:] = 1; A = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
for it in range(DIFF_IT):
    Wm = 0.5 * Wm + 0.5 * (A @ Wm); Wm.data[Wm.data < 2e-3] = 0; Wm.eliminate_zeros()
# wider, softer blend where the wing joins the back (wing root / upper arm): spreads the fold stretch
wr = np.isin(lab, [NI[n] for n in names if n.startswith(('wing_root', 'wing_upperarm', 'clavicle')) or n in ('spine_03', 'spine_02', 'neck_01', 'neck_02')])
wr = (A @ (A @ wr.astype(float))) > 0
Dm, Dn = sp.diags(wr.astype(float)), sp.diags((~wr).astype(float))
for it in range(int(sys.argv[2]) if len(sys.argv) > 2 else 120):
    Wm = Dm @ (A @ Wm) + Dn @ Wm; Wm.data[Wm.data < 2e-3] = 0; Wm.eliminate_zeros()
Wm = (sp.diags(1 / np.maximum(np.asarray(Wm.sum(1)).ravel(), 1e-9)) @ Wm).tocsr()
print('blend + diffusion', DIFF_IT, f'{time.time()-t0:.0f}s', flush=True)

# ---------------- jaw split along the mouth line
JH = np.array(FM['jaw_hinge'])
if MC is not None: xs, YE, H_ = MC['xs'], MC['YE'], MC['H']; cz = float(MC['ZC'][0]); cy = float(YE[0] - H_[0] / 2); XC = float(MC['xc'])
def jawfrac(X, Y, Z, soft=True):
    ax = np.abs(X)
    yslit = np.interp(np.clip(ax, 0, XC), xs[len(xs) // 2:], (YE - H_ / 2)[len(xs) // 2:])
    # behind the corners the line runs back to the hinge
    tb = np.clip((cz - Z) / max(cz - JH[2], 1e-6), 0, 1)
    yline = np.where((Z >= cz) & (ax < XC + 0.001), yslit, cy + (JH[1] - cy) * tb)
    width = np.where((Z >= cz) & (ax < XC + 0.001), 0.0025 if soft else 0.001, 0.006 + 0.03 * tb)
    J = smooth01((yline - Y) / width + 0.5)
    return J * smooth01((Z - (JH[2] - 0.05)) / 0.06) * (Y > -0.12) * (Y < 0.22)
hj, jj = NI['head'], NI['jaw']
inhead = np.isin(lab, [hj, NI['neck_06'], NI['ear_frill_L'], NI['ear_frill_R']])
J = np.where(inhead, jawfrac(Q[:, 0], Q[:, 1], Q[:, 2]), 0.0) if MC is not None else np.zeros(len(Q))
OPEN = bool(CFG['mouth'].get('open'))
if OPEN:      # pre-built open mouth: split along the side-view lip line (z,y polyline from tip back to the hinge), no rim loop
    _ol = np.array(sorted(CFG['mouth']['open']['line'])); JH = np.array(FM['jaw_hinge'])
    _zz = Q[:, 2]; _yl = np.interp(_zz, _ol[:, 0], _ol[:, 1]); _tb = np.clip((_ol[0, 0] - _zz) / max(_ol[0, 0] - JH[2], 1e-6), 0, 1)
    _w = CFG['mouth']['open'].get('width', 0.004) + 0.03 * _tb
    Jo = smooth01((_yl - Q[:, 1]) / _w + 0.5) * smooth01((_zz - (JH[2] - 0.05)) / 0.06) * (np.abs(Q[:, 0]) < CFG['mouth']['open'].get('xmax', 0.2))
    J = np.where(inhead, Jo, 0.0); UPv = np.zeros(0, np.int64); LOv = np.zeros(0, np.int64)
else:
    # near the slit the geometric line is ambiguous (the slit is ~2 mm tall): split by topology instead.
    # hole boundary -> upper arc (head) / lower arc (jaw); J = d_up / (d_up + d_lo) over the surface, blended out by 4 cm
    _, loop = cKDTree(Q).query(np.load(WORK / 'face_rims.npz')['mouth_0'])      # closed rim loop from the face cut (02b), exact vertices
    loop = np.roll(loop, -int(np.argmax(Q[loop, 0]))); i1 = int(np.argmin(Q[loop, 0]))
    A_, B_ = loop[1:i1], loop[i1 + 1:]       # arcs by loop ORDER between the corners (never by y on a 2 mm slit, mouth rule); 295/524 points: arcs have different density
    UPv, LOv = (A_, B_) if Q[A_, 1].mean() > Q[B_, 1].mean() else (B_, A_)
    print('mouth rim verts', len(loop), 'upper', len(UPv), 'lower', len(LOv))
    du = cg.dijkstra(G, directed=False, indices=UPv, min_only=True, limit=0.08)
    dl = cg.dijkstra(G, directed=False, indices=LOv, min_only=True, limit=0.08)
    du = np.where(np.isfinite(du), du, 0.08); dl = np.where(np.isfinite(dl), dl, 0.08)
    near = np.minimum(du, dl) < 0.08
    Jt = du / np.maximum(du + dl, 1e-9); Jt = smooth01((Jt - 0.5) * 1.6 + 0.5)      # a little sharper, still 0 / 1 on the edges
    bw = smooth01(1 - np.minimum(du, dl) / 0.04)
    J = np.where(near, bw * Jt + (1 - bw) * J, J)
    # the upper-lip shelf (in front of the inner lip corner) always belongs to the head
    ZCm = MC['ZC']; zcx = np.interp(Q[:, 0], xs, ZCm); yex = np.interp(Q[:, 0], xs, YE)
    shelf = (np.abs(Q[:, 0]) < XC) & (Q[:, 2] > zcx + 0.0012) & (Q[:, 1] > yex - 0.012) & (Q[:, 1] < yex + 0.03)
    J = np.where(shelf, J * smooth01(1 - (Q[:, 2] - zcx - 0.0012) / 0.002), J)
    # relax J around the mouth (corners especially) so the opening spreads the stretch instead of tearing streaks
    A1 = G.copy(); A1.data[:] = 1; A1 = sp.diags(1 / np.maximum(np.asarray(A1.sum(1)).ravel(), 1)) @ A1
    reg = (np.minimum(du, dl) < 0.03) & ~shelf
    cornerish = np.abs(Q[:, 0]) > XC - 0.035
    for _ in range(60):
        Jn = A1 @ J; J = np.where(reg & cornerish, Jn, J); J[UPv] = 0; J[LOv] = 1
    # towards the corners both lips meet the middle (lens-shaped opening, stretch spread along the lip)
    tc = smooth01((np.abs(Q[:, 0]) - (XC - 0.04)) / 0.04) * (np.minimum(du, dl) < 0.03)
    J = J * (1 - 0.8 * tc) + 0.5 * 0.8 * tc
    for _ in range(20):
        Jn = A1 @ J; J = np.where(reg & cornerish, Jn, J)
    np.save(WORK / 'mouth_rim_up.npy', UPv); np.save(WORK / 'mouth_rim_lo.npy', LOv)
if CFG['mouth'].get('pin_box'):      # [z0, z1, y0, y1, xabs]: tiny upper-lip teeth/nubs sit on the lip line and stretch into strands when the jaw opens; keep everything in the box on the head
    pb_ = CFG['mouth']['pin_box']; inb_ = (Q[:, 2] > pb_[0]) & (Q[:, 2] < pb_[1]) & (Q[:, 1] > pb_[2]) & (Q[:, 1] < pb_[3]) & (np.abs(Q[:, 0]) < pb_[4]); J = np.where(inb_, 0.0, J); print('pin_box: pinned', int(inb_.sum()), flush=True)
Wc = Wm.tocsc(); src_cols = [hj, NI['neck_06'], NI['neck_05'], NI['ear_frill_L'], NI['ear_frill_R'], NI['crest_01']]
for c in src_cols:
    col = Wc[:, c].toarray().ravel(); move = col * J
    Wm = Wm + sp.csr_matrix((move, (np.arange(NV), np.full(NV, jj))), shape=(NV, NB)) - sp.csr_matrix((move, (np.arange(NV), np.full(NV, c))), shape=(NV, NB))
Wm.eliminate_zeros(); jawtot = np.asarray(Wm[:, jj].todense()).ravel()

# ---------------- local influences
def allowed(i):
    p_ = par[i]; s = {p_} | set(kids[p_]) | ({par[p_]} if par[p_] >= 0 else set())
    if names[p_] in ('head', 'jaw'): s |= {hj, jj, NI['neck_06'], NI['crest_01']}
    else:
        for k in list(s):
            if k >= 0: s |= {k} | set(kids[k]) | ({par[k]} if par[k] >= 0 else set())
        s |= {NI[n] for n in names if n.startswith(('spine_', 'neck_0', 'clavicle', 'pelvis', 'thigh', 'upperarm', 'wing_root', 'wing_upperarm'))}
    return np.array(sorted(s))
locs = []
for i, b in enumerate(BONES):
    if b['kind'] != 'loc': continue
    r, m = b['r'], b['m']; d = segdist(Q, i); sel = np.flatnonzero(d < r); sel = sel[np.isin(lab[sel], allowed(i))]
    w = m * smooth01(1 - d[sel] / r)
    if b.get('side') == 'up': w *= 1 - jawtot[sel]
    if b.get('side') == 'lo': w *= jawtot[sel]
    if b['name'].startswith('lip_lower') and CFG.get('lip_lower_boost'): w = np.minimum(w * CFG['lip_lower_boost'], 0.95)   # top4 truncation near the corner drops weak lip bones
    keep = w > 2e-3; locs.append((i, sel[keep], w[keep]))
S = np.zeros(NV)
for i, v, w in locs: S[v] += w
scale = np.where(S > 0.9, 0.9 / np.maximum(S, 1e-9), 1.0)
Wm = sp.diags(1 - np.minimum(S, 0.9)) @ Wm
add = sp.csr_matrix((np.concatenate([w * scale[v] for i, v, w in locs]), (np.concatenate([v for i, v, w in locs]), np.concatenate([np.full(len(v), i) for i, v, w in locs]))), shape=(NV, NB))
Wm = (Wm + add).tocsr()

def top4(Wm):
    C = Wm.tocoo(); r, c, v = C.row, C.col, C.data; o = np.lexsort((-v, r)); r, c, v = r[o], c[o], v[o]
    start = np.searchsorted(r, np.arange(Wm.shape[0])); rank = np.arange(len(r)) - start[r]; k = rank < 4
    J4 = np.zeros((Wm.shape[0], 4), np.uint16); W4 = np.zeros((Wm.shape[0], 4), np.float32); J4[r[k], rank[k]] = c[k]; W4[r[k], rank[k]] = v[k]
    W4 /= np.maximum(W4.sum(1, keepdims=True), 1e-9); return J4, W4
J4, W4 = top4(Wm)
out = {f'{NAME}_Body': (J4[wid], W4[wid])}
np.save(WORK / 'labels.npy', lab[wid].astype(np.int16)); np.save(WORK / 'body_wid.npy', wid)
btree = cKDTree(P); BJ, BW = J4[wid], W4[wid]
print('body done', f'{time.time()-t0:.0f}s', flush=True)

# ---------------- parts
def rigid(n, bone):
    k = len(pos(n)); Jm = np.zeros((k, 4), np.uint16); Wt = np.zeros((k, 4), np.float32); Jm[:, 0] = NI[bone]; Wt[:, 0] = 1; return Jm, Wt
def from_body(pts):
    _, i = btree.query(pts); return BJ[i].copy(), BW[i].copy()
def mix(Ja, Wa, Jb, Wb, t):
    """blend two 4-influence sets with factor t (0 -> a, 1 -> b), keep top 4"""
    n = len(Ja); M = sp.lil_matrix((n, NB))
    rows = np.repeat(np.arange(n), 4)
    Ma = sp.csr_matrix((((1 - t)[:, None] * Wa).ravel(), (rows, Ja.ravel())), shape=(n, NB))
    Mb = sp.csr_matrix(((t[:, None] * Wb).ravel(), (rows, Jb.ravel())), shape=(n, NB))
    return top4((Ma + Mb).tocsr())
for n in meshes:
    if n == f'{NAME}_Body': continue
    p = pos(n); k = len(p)
    if n.startswith('Eyeball_'): out[n] = rigid(n, 'eye_' + n[-1]); continue
    if n.startswith('Eyelid_'): out[n] = rigid(n, ('eyelid_upper_' if 'Upper' in n else 'eyelid_lower_') + n[-1]); continue
    if n.startswith('Eye_socket'):
        # rim ring copies the body; inner rings fade to head
        Jb, Wb = from_body(p); Jh, Wh = rigid(n, 'head'); ring = np.arange(k) // (k // 4); t = np.clip((ring - 0.5) / 2.5, 0, 1)
        out[n] = mix(Jb, Wb, Jh, Wh, t); continue
    if n.startswith(('Tooth_Upper', 'Gum_Upper', 'Upper_Gum')): out[n] = rigid(n, 'head'); continue
    if n.startswith(('Tooth_Lower', 'Gum_Lower', 'Lower_Gum')):
        # follow the lower-lip skin exactly (nearest jaw-dominated body vertex), so nothing pokes through when the jaw opens
        jwv = (W4 * (J4 == jj)).sum(1); cand = np.flatnonzero(jwv > 0.6); cand = cand[np.linalg.norm(Q[cand] - p.mean(0), axis=1) < 0.12]
        _, ii = cKDTree(Q[cand]).query(p); out[n] = (J4[cand[ii]], W4[cand[ii]]); continue
    if n.startswith('Lip_Roll_'):
        src = UPv if n.endswith('Upper') else LOv; _, ii = cKDTree(Q[src]).query(p); out[n] = (J4[src[ii]], W4[src[ii]]); continue
    if n == 'Mouth_Interior_Lining' and OPEN:      # prebuilt lining: plain head/jaw split along the lip line
        jf = FJ[n]; Jm = np.zeros((k, 4), np.uint16); Wt = np.zeros((k, 4), np.float32); Jm[:, 0] = hj; Jm[:, 1] = jj; Wt[:, 0] = 1 - jf; Wt[:, 1] = jf; out[n] = (Jm, Wt); continue
    if n == 'Mouth_Interior_Lining':
        jf = FJ[n]; NM = 200; ring = np.minimum(np.arange(k) // NM, 99)
        # rim copies the body weights of the SAME lip (upper rim -> upper lip edge, lower -> lower)
        tu, tl = cKDTree(Q[UPv]), cKDTree(Q[LOv]); _, iu = tu.query(p); _, il = tl.query(p)
        Jb = np.where((jf < 0.5)[:, None], J4[UPv[iu]], J4[LOv[il]]); Wb = np.where((jf < 0.5)[:, None], W4[UPv[iu]], W4[LOv[il]])
        Jm = np.zeros((k, 4), np.uint16); Wt = np.zeros((k, 4), np.float32); Jm[:, 0] = hj; Jm[:, 1] = jj; Wt[:, 0] = 1 - jf; Wt[:, 1] = jf
        t = np.clip((ring - 1) / 1.5, 0, 1).astype(float)
        out[n] = mix(Jb, Wb, Jm, Wt, t); continue
    if n == 'Tongue':
        tb = [NI[f'tongue_{i:02d}'] for i in range(1, 5)]; zj = np.array([H[i][2] for i in tb] + [T[tb[-1]][2]])
        f_ = np.interp(p[:, 2], (zj[:-1] + zj[1:]) / 2, np.arange(4)); lo = np.floor(f_).astype(int); hi = np.minimum(lo + 1, 3); t = f_ - lo
        Jm = np.zeros((k, 4), np.uint16); Wt = np.zeros((k, 4), np.float32); Jm[:, 0] = np.array(tb)[lo]; Jm[:, 1] = np.array(tb)[hi]; Wt[:, 0] = 1 - t; Wt[:, 1] = t
        base = p[:, 2] < zj[0] + 0.01; Jm[base, 2] = jj; Wt[base, 2] = 0.5 * (1 - (p[base, 2] - zj[0]) / 0.01).clip(0, 1)
        Wt /= Wt.sum(1, keepdims=True); out[n] = (Jm, Wt); continue
    raise SystemExit('unhandled mesh ' + n)
np.savez(WORK / 'weights.npz', **{k + '__J': v[0] for k, v in out.items()}, **{k + '__W': v[1] for k, v in out.items()})
cnt = np.bincount(J4.ravel()[(W4 > 0.05).ravel()], minlength=NB)
dead = [names[i] for i in range(NB) if cnt[i] == 0 and kind[i] not in ('lid', 'rigid', 'none') and not names[i].startswith('tongue')]
zero = int((W4.sum(1) < 0.99).sum())
rep = dict(welded_verts=int(NV), zero_weight_verts=zero, max_influences=4, bones_without_body_influence=dead, diffusion_iterations=DIFF_IT,
           seconds=round(time.time() - t0))
jdump(rep, QA / 'weights.json'); print(rep)


