"""Build the separate face parts (pure numpy) and merge them with the cut body into WORK/hero_face.glb.
Parts: Eyeball_L/R (round pupil, glossy amber iris, pivot = eye centre), Eye_socket_L/R (dark rim cuff),
Eyelid_Upper/Lower_L/R (real lid shells, hidden under the skin at rest, close by rotating about the eye centre),
Mouth_Interior_Lining, Gum_Upper/Lower, Tooth_* (small baby teeth), Tongue.
Writes face_meta.json (eye centres, axes, lid close angles, jaw hinge) for the rig and animation steps."""
import sys, json, numpy as np
from mh_common import *
from scipy.spatial import cKDTree

C = json.load(open(WORK / 'face_contours.json'))
R = np.load(WORK / 'face_rims.npz'); MC = np.load(WORK / 'mouth_curve.npz') if (WORK / 'mouth_curve.npz').exists() else None
gb, bb = read(WORK / 'body_cut.glb'); prb = gb['meshes'][0]['primitives'][0]
BP = acc(gb, bb, prb['attributes']['POSITION']).astype(np.float64); BN = acc(gb, bb, prb['attributes']['NORMAL']).astype(np.float64)
BUV = acc(gb, bb, prb['attributes']['TEXCOORD_0'])
VC = None
TREE = cKDTree(BP)


def lin(c): c = np.asarray(c, float) / 255; return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
def unit(v): v = np.asarray(v, float); return v / np.linalg.norm(v, axis=-1, keepdims=True)
def slerp(a, b, t):
    a = unit(a); b = unit(b); d = np.clip((a * b).sum(-1, keepdims=True), -1, 1); om = np.arccos(d)
    so = np.sin(om); so = np.where(so < 1e-6, 1, so)
    return np.where(om < 1e-6, a, (np.sin((1 - t) * om) * a + np.sin(t * om) * b) / so)


def vnormals(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); N = np.zeros_like(V)
    for k in range(3): np.add.at(N, F[:, k], fn)
    return unit(N + 1e-20)


def rings(rr, closed=True, ends=(), flip=False):
    """rr: list of rings [N,3]; returns V, F (quads split).  ends: list of (ring_index, point)"""
    N = len(rr[0]); V = np.concatenate(rr); F = []
    M = N if closed else N - 1
    for i in range(len(rr) - 1):
        for j in range(M):
            k = (j + 1) % N; a, b_, c, d = i * N + j, i * N + k, (i + 1) * N + k, (i + 1) * N + j
            F += [(a, b_, c), (a, c, d)]
    V = list(V)
    for ri, pt in ends:
        q = len(V); V.append(pt); o = ri * N
        for j in range(M):
            k = (j + 1) % N; F.append((o + j, q, o + k) if ri == 0 else (o + j, o + k, q))
    F = np.array(F)
    if flip: F = F[:, ::-1]
    return np.array(V), F


def resample(loop, N):
    loop = np.asarray(loop); seg = np.linalg.norm(np.diff(np.r_[loop, loop[:1]], axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]; t = np.linspace(0, s[-1], N, endpoint=False)
    P = np.r_[loop, loop[:1]]
    return np.stack([np.interp(t, s, P[:, k]) for k in range(3)], 1)


PARTS = []   # dict(name, V, F, C (linear rgba), mat, node_t (translation) , extra)
def part(name, V, F, col, mat, t=None, **kw):
    V = np.asarray(V, float); F = np.asarray(F, np.int64)
    col = np.asarray(col, float)
    if col.ndim == 1: col = np.tile(col, (len(V), 1))
    if col.shape[1] == 3: col = np.c_[col, np.ones(len(V))]
    PARTS.append(dict(name=name, V=V, F=F, C=col, mat=mat, t=t, **kw))


def inside_report(name, V, margin=0.0):
    d, i = TREE.query(V); s = ((V - BP[i]) * BN[i]).sum(1)
    return dict(part=name, outside=int((s > margin).sum()), min_clearance_mm=round(float(d.min()) * 1000, 2))


meta = {'eyes': {}}
QAr = []
# skin colour around the eyes (for lids)
from PIL import Image
import io
Image.MAX_IMAGE_PIXELS = None
img = gb['images'][gb['materials'][0]['pbrMetallicRoughness']['baseColorTexture']['index']]
v_ = gb['bufferViews'][img['bufferView']]
TEX = np.asarray(Image.open(io.BytesIO(bb[v_['byteOffset']:v_['byteOffset'] + v_['byteLength']])).convert('RGB').reduce(4))

def skin_rgb(pts):
    _, i = TREE.query(pts); u = BUV[i]; H_, W_ = TEX.shape[:2]
    return TEX[np.clip((u[:, 1] % 1) * H_, 0, H_ - 1).astype(int), np.clip((u[:, 0] % 1) * W_, 0, W_ - 1).astype(int)]

# ======================= EYES
for side, s in (('L', 1), ('R', -1)):
    e = C[f'eye_{side}']; w, up, right = (np.array(e[k]) for k in ('w', 'up', 'right')); cs0 = np.array(e['cs'])
    EC = CFG['eyes'][side]; RR = EC['radius_range']
    rim = resample(R[f'eye_{side}_0'], 240)
    # orient the rim counter-clockwise when seen along -w
    a_ = (rim - cs0) @ right; b_ = (rim - cs0) @ up
    if np.sum(a_ * np.roll(b_, -1) - b_ * np.roll(a_, -1)) < 0: rim = rim[::-1]
    # choose the eyeball centre/radius: as far forward as the rim allows (4 mm clearance for lids + cuff)
    best = None
    if EC.get('fit', 'sphere') == 'sphere':     # sculpted eyeball in the source: refit a sphere to the removed surface (robust)
        Q_ = np.load(WORK / f'face_removed_eye_{side}.npy'); keep_ = np.ones(len(Q_), bool)
        for _ in range(6):
            q_ = Q_[keep_]; A_ = np.c_[2 * q_, np.ones(len(q_))]; sol = np.linalg.lstsq(A_, (q_ ** 2).sum(1), rcond=None)[0]
            c_ = sol[:3]; r_ = float(np.sqrt(sol[3] + c_ @ c_)); res_ = np.abs(np.linalg.norm(Q_ - c_, axis=1) - r_)
            keep_ = res_ < max(0.004, np.percentile(res_, 60))
        print(side, 'sphere fit', c_.round(4), round(r_, 4), 'inliers', int(keep_.sum()), 'of', len(Q_), 'rms mm', round(float(res_[keep_].std()) * 1000, 2))
        best = (0.0, c_ + EC.get('shift', 0.0) * w, r_ + EC.get('r_add', 0.0))
    if EC.get('fit') == 'rim': best = (0.0, cs0, 0.03)      # replaced by the rim refit below
    if EC.get('ball'): best = (0.0, np.array(EC['ball']['c'], float), float(EC['ball']['r']))      # explicit eyeball (centre, radius) taken from a prebuilt source eyeball
    for dx in ([] if best else np.linspace(-0.03, 0.03, 13)):
        for dy in np.linspace(-0.03, 0.03, 13):
            for dz in np.linspace(-0.04, 0.03, 15):
                c = cs0 + dx * right + dy * up + dz * w; r = np.linalg.norm(rim - c, axis=1).min() - 0.004
                if not RR[0] <= r <= RR[1]: continue
                front = (c - cs0) @ w + r
                score = front - 0.3 * abs(dx) - 0.3 * abs(dy)
                if best is None or score > best[0]: best = (score, c, r)
    _, ce, re_ = best
    # A ball that sits in front of its own rim makes the lid angles wrap to +-180 deg: the lid becomes a full sphere and the eye never opens.
    if np.degrees(np.arccos(np.clip(unit(rim - ce) @ w, -1, 1))).max() > 90 or EC.get('fit') == 'rim':
        c0 = rim.mean(0); half = np.linalg.norm((rim - c0) - ((rim - c0) @ w)[:, None] * w, axis=1).max()
        ce = c0 - w * half / np.tan(np.radians(50)); re_ = float(np.linalg.norm(rim - ce, axis=1).min() - 0.003)
        print(side, 'eye fit rejected (rim behind the ball), refit from the rim', ce.round(4), round(re_, 4))
    # gaze: through the painted iris centre (measured on the eye-axis render: 4.75 cm medial of the axis)
    target = np.array(e['target']); iris_pt = target + EC['gaze_offset'][0] * right + EC['gaze_offset'][1] * up
    gaze = unit(iris_pt - ce)
    if EC.get('fit', 'sphere') == 'sphere':      # the painted/sculpted iris centre is seen along the view axis: hit the sphere with that ray
        o_ = iris_pt + w * 0.3; b_ = o_ - ce; disc = (b_ @ w) ** 2 - (b_ @ b_ - re_ ** 2)
        if disc > 0: gaze = unit(o_ - w * (b_ @ w - np.sqrt(disc)) - ce)
    print(side, 'eye centre', ce.round(4), 'radius', round(re_, 4), 'gaze', gaze.round(3), 'front gain mm', round(_ * 1000, 1))
    # ---------- eyeball (full sphere, dense around the iris)
    gu = unit(np.cross(up, gaze)); gv = np.cross(gaze, gu)
    th = np.r_[np.linspace(0.004, 0.72, 84), np.linspace(0.74, np.pi - 0.01, 44)]
    NS = 192; ph = np.arange(NS) * 2 * np.pi / NS
    dirs = [np.cos(t) * gaze + np.sin(t) * (np.cos(ph)[:, None] * gu + np.sin(ph)[:, None] * gv) for t in th]
    rr = [re_ * d for d in dirs]
    V, F = rings(rr, ends=[(0, re_ * gaze), (len(rr) - 1, -re_ * gaze)], flip=True)
    D = unit(V)
    tt = np.arccos(np.clip(D @ gaze, -1, 1)); pp = np.arctan2(D @ gv, D @ gu)
    IR, PR = CFG.get('iris_rad', 0.66), CFG.get('pupil_rad', 0.37)         # iris / pupil angular radius (rad)
    col = np.tile(lin(CFG.get('sclera_rgb', [240, 234, 222])), (len(V), 1))
    x = np.clip(tt / IR, 0, 1)
    fib = 0.5 * np.sin(pp * 37 + 1.3 * (s > 0)) + 0.3 * np.sin(pp * 61 + 2.1) + 0.2 * np.cos(pp * 23 + x * 9)
    IB, ID = np.array(CFG.get('iris_rgb', [236, 184, 72]), float), np.array(CFG.get('iris_delta', [60, 66, 44]), float)
    iris = np.stack([IB[0] - ID[0] * x, IB[1] - ID[1] * x, IB[2] - ID[2] * x], 1) * (1 + 0.10 * fib[:, None] * (x[:, None] > 0.55))
    iris = np.where((x > 0.86)[:, None], iris * (0.35 + 0.65 * (1 - (x[:, None] - 0.86) / 0.14)), iris)
    glow = np.clip(1 - (tt - PR) / 0.08, 0, 1)[:, None]; iris = iris * (1 - 0.25 * glow) + np.array(CFG.get('iris_glow', [245, 200, 90]), float) * 0.25 * glow
    m_ir = tt < IR; col[m_ir] = lin(np.clip(iris[m_ir], 0, 255))
    pupil_width = {'round': 1.0, 'slit': 0.30}[CFG['pupil_shape']]
    m_pu = tt * np.hypot(np.cos(pp) / pupil_width, np.sin(pp)) < PR; col[m_pu] = lin([14, 9, 7])
    # catchlights: same world-side light for both eyes (upper left as seen from the front)
    for off, rad in (((-0.20, 0.24), 0.075), ((0.17, -0.20), 0.032)):
        hd = unit(gaze + off[0] * np.array([1, 0, 0]) + off[1] * np.array([0, 1, 0]))
        hl = np.arccos(np.clip(D @ hd, -1, 1)) < rad; col[hl] = lin([255, 255, 252])
    part(f'Eyeball_{side}', V, F, col, 'M_Eye', t=ce)
    QAr.append(inside_report(f'Eyeball_{side}', V + ce, -0.0005))
    # ---------- socket cuff: rim -> just above the eyeball, dark lid line + inner shadow
    dr = unit(rim - ce); cdir = unit(dr.mean(0))
    rad_rim = np.linalg.norm(rim - ce, axis=1)
    from scipy.ndimage import uniform_filter1d as uf
    dsm = lambda k: unit(uf(uf(dr, k, axis=0, mode='wrap'), k, axis=0, mode='wrap'))      # smoothed rim directions (no sharp corners inside)
    rsm = lambda k: uf(uf(rad_rim, k, mode='wrap'), k, mode='wrap')
    q1 = ce + slerp(dsm(7), cdir, 0.014) * (rsm(7) - 0.0015)[:, None]
    q2 = ce + slerp(dsm(25), cdir, 0.040) * (np.maximum(re_ + 0.0045, rsm(25) * 0.5 + (re_ + 0.0045) * 0.5))[:, None]
    q3 = ce + slerp(dsm(41), cdir, 0.075) * (re_ + 0.0036)
    V, F = rings([rim, q1, q2, q3], flip=False)
    # face winding: normals should point away from the eye centre-ish (toward the viewer); fix by test
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); ctr = V[F].mean(1)
    if ((fn * (ctr - ce)).sum(1) @ np.ones(len(F))) < 0: F = F[:, ::-1]
    sk_ = lin(skin_rgb(rim + CFG.get('lid_skin_sample_m', 0.04) * unit(rim - ce)).mean(0))      # cuff = shaded skin, never black (a black cuff showed as a wedge at the eye corner)
    col = np.r_[np.tile(sk_ * 0.62, (240, 1)), np.tile(sk_ * 0.45, (240, 1)), np.tile(sk_ * 0.30, (480, 1))]
    part(f'Eye_socket_{side}', V, F, col, 'M_EyeSocket')
    # ---------- eyelids (shells around the eyeball, rotate about 'right' through the eye centre)
    rgt = right; fwd = unit(w - (w @ rgt) * rgt); upv = np.cross(fwd, rgt)    # +Y-ish. (cross(rgt, fwd) was -Y: 'Upper' lid sat below and every blink rotated the lids away from the eye, Moon bug) rotation frame (fwd/up in the lid plane)
    al = np.arctan2(dr @ upv, dr @ fwd); ga = np.arcsin(np.clip(dr @ rgt, -1, 1))
    if EC.get('lid_alpha'): al = np.radians(EC['lid_alpha']); ga = np.array([1.2])      # prebuilt eye hole: the cut rim is only a sliver, use the measured opening [low, high] in degrees
    a_top, a_bot = al.max(), al.min(); a_mid = 0.5 * (a_top + a_bot) - 0.05
    g_max = min(np.abs(ga).max() + 0.25, 1.45)
    skin = lin(skin_rgb(rim + CFG.get('lid_skin_sample_m', 0.04) * unit(rim - ce)).mean(0))     # sample beyond the dark band round the opening
    lids = {}
    for which, edge0, sign, rad in (('Upper', a_top + 0.09, 1, re_ + 0.0022), ('Lower', a_bot - 0.09, -1, re_ + 0.0012)):
        span = abs(edge0 - a_mid) + 0.30
        A = edge0 + sign * np.linspace(0, span, 22)          # from the lid edge away from the opening
        G = np.linspace(-g_max, g_max, 72)
        def pt(a, g, r): return ce + r * (np.cos(g)[..., None] * (np.cos(a)[..., None] * fwd + np.sin(a)[..., None] * upv) + np.sin(g)[..., None] * rgt)
        outer = [pt(np.full(len(G), a), G, rad + 0.0009) for a in A]
        inner = [pt(np.full(len(G), a), G, rad) for a in A[::-1]]
        # closed thin shell: outer sheet, edge strip, inner sheet, back strip (open sides are hidden under the skin)
        rr_ = outer + inner + [outer[0]]
        V, F = rings(rr_, closed=False)
        fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); ctr = V[F].mean(1)
        out_rows = F[:, 0] < len(G) * len(A)
        if ((fn[out_rows] * (ctr[out_rows] - ce)).sum(1)).mean() < 0: F = F[:, ::-1]
        k = np.r_[np.arange(len(A)), np.arange(len(A))[::-1], [0]]   # ring index -> distance from the edge
        frac = np.repeat(k / (len(A) - 1), len(G))
        col = np.tile(skin, (len(V), 1))
        lash = frac < 0.07
        col[lash] = lin([38, 26, 30]) if which == 'Upper' else lin([90, 70, 75])
        part(f'Eyelid_{which}_{side}', V, F, col, 'M_Eyelid')
        close = (edge0 - a_mid - (0.02 if which == 'Upper' else -0.02))
        lids[which] = dict(rest_edge_rad=float(edge0), close_rotation_deg=float(np.degrees(close)), radius=float(rad))
        QAr.append(inside_report(f'Eyelid_{which}_{side}', V, -0.0002))
    meta['eyes'][side] = dict(center=ce.tolist(), radius=float(re_), gaze=gaze.tolist(), lid_axis_right=rgt.tolist(),
                              lid_fwd=fwd.tolist(), lid_up=upv.tolist(), opening_alpha=[float(a_bot), float(a_top)],
                              lids=lids, iris_rad=IR, pupil_rad=PR)

# ======================= MOUTH (closed slit, hidden interior)
OPEN = bool(CFG['mouth'].get('open'))
if not OPEN:
    xs, YE, ZF, ZC, H = MC['xs'], MC['YE'], MC['ZF'], MC['ZC'], MC['H']; XC = float(MC['xc'])
    rim = resample(R['mouth_0'], 200)
    # start at the leftmost point (+x), go along the top first
    i0 = int(np.argmax(rim[:, 0])); rim = np.roll(rim, -i0, 0)
    if rim[len(rim) // 4, 1] < rim[3 * len(rim) // 4, 1]: rim = np.r_[rim[:1], rim[1:][::-1]]
    NM = len(rim)
    # param: top half j<NM/2 goes +x -> -x on the lip underside, bottom half back on the lower lip
    mid_y = np.interp(rim[:, 0], xs, YE - H / 2)
    i1 = int(np.argmin(rim[:, 0]))          # rim starts at max x; arc 0..i1 vs i1..end
    arcA = np.zeros(NM, bool); arcA[:i1 + 1] = True
    is_top = arcA if rim[arcA, 1].mean() > rim[~arcA, 1].mean() else ~arcA
    ZCx = lambda x: np.interp(x, xs, ZC); YEx = lambda x: np.interp(x, xs, YE)
    rim_raw = rim.copy()
    _k = 9; rim = np.stack([np.convolve(np.r_[rim_raw[-_k:, j], rim_raw[:, j], rim_raw[:_k, j]], np.ones(2 * _k + 1) / (2 * _k + 1), 'valid') for j in range(3)], 1)
    def ring_at(depth, xscale, top_up, bot_dn, corner_round=0.6):
        x = rim[:, 0] * xscale; yb = YEx(rim[:, 0]) - 0.0012
        # rounded corners: vertical opening shrinks near |x|->max
        taper = np.sqrt(np.clip(1 - (np.abs(rim[:, 0]) / (XC + 0.001)) ** 2, 0, 1)) ** corner_round
        y = np.where(is_top, yb + top_up * taper, yb - bot_dn * taper)
        z = np.minimum(rim[:, 2], ZCx(rim[:, 0])) - depth - 0.012 * (1 - taper) * (depth > 0.003)
        if depth < 0.006: y = 0.5 * y + 0.5 * (rim[:, 1] + np.where(is_top, 1, -1) * 0.5 * np.abs(y - yb))
        return np.c_[x, y, z]
    RS = [rim_raw,
          ring_at(0.005, 0.975, 0.0025, 0.0008),
          ring_at(0.014, 0.93, 0.009, 0.005),
          ring_at(0.030, 0.86, 0.018, 0.016),
          ring_at(0.050, 0.78, 0.024, 0.030),
          ring_at(0.080, 0.66, 0.022, 0.028),
          ring_at(0.110, 0.48, 0.016, 0.020),
          ring_at(0.130, 0.26, 0.009, 0.011)]
    def push_inside(V, clear=0.0015, it=4):
        V = V.copy()
        for _ in range(it):
            d, i = TREE.query(V); s = ((V - BP[i]) * BN[i]).sum(1); bad = s > -clear
            if not bad.any(): break
            V[bad] -= (s[bad] + clear)[:, None] * BN[i[bad]]
        return V
    RS = [RS[0]] + [push_inside(r_, 0.0008, 2) for r_ in RS[1:]]
    back = np.array([0, YE[len(YE) // 2] - 0.004, ZC[len(ZC) // 2] - 0.15])
    V, F = rings(RS, ends=[(len(RS) - 1, back)])
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); ctr = V[F].mean(1)
    cav = np.array([0, YE[len(YE) // 2], ZC[len(ZC) // 2] - 0.06])
    if ((fn * (cav - ctr)).sum(1)).mean() < 0: F = F[:, ::-1]         # normals face into the cavity
    ringi = np.r_[np.repeat(np.arange(len(RS)), NM), [len(RS)]]
    cols = np.array([lin([196, 128, 138]), lin([170, 92, 104]), lin([128, 52, 64]), lin([92, 30, 42]), lin([66, 18, 28]), lin([48, 12, 20]), lin([34, 8, 14]), lin([24, 6, 10]), lin([20, 5, 8])])
    col = cols[ringi]
    jawfrac = np.r_[np.tile((~is_top).astype(float), len(RS)), [0.5]]
    # corners blend
    cx = np.r_[np.tile(np.abs(rim[:, 0]), len(RS)), [0]]
    jawfrac = np.where(cx > XC - 0.013, 0.5 + (jawfrac - 0.5) * np.clip((XC + 0.001 - cx) / 0.014, 0, 1), jawfrac)
    part('Mouth_Interior_Lining', V, F, col, 'M_Mouth', jaw=jawfrac)
    QAr.append(inside_report('Mouth_Interior_Lining', V[len(rim):], -0.0005))

    # ---------- lip rolls: soft rounded lip edges that cover the raw cut edge (upper -> head side, lower -> jaw side)
    def lip_roll(name, sel, top):
        P_ = rim_raw[sel]; o = np.argsort(P_[:, 0]); P_ = P_[o]
        bx = np.linspace(-XC + 0.002, XC - 0.002, 81); cl = []
        for x in bx:
            m = np.abs(P_[:, 0] - x) < 0.006
            q = P_[m] if m.sum() >= 3 else P_[np.argsort(np.abs(P_[:, 0] - x))[:3]]
            cl.append([x, np.median(q[:, 1]), np.max(q[:, 2]) if top else np.median(q[:, 2])])
        cl = np.array(cl); k = 4
        cl[:, 1:] = np.stack([np.convolve(np.pad(cl[:, j], k, mode='edge'), np.ones(2 * k + 1) / (2 * k + 1), 'valid') for j in (1, 2)], 1)
        tap = np.sqrt(np.clip(1 - (bx / XC) ** 2, 0, 1))
        r = 0.0006 + 0.0019 * tap ** 0.5
        sg = 1 if top else -1
        cen = cl + np.c_[np.zeros_like(bx), -sg * 0.35 * r, -0.55 * r]
        Tg = unit(np.gradient(cen, axis=0)); NS = 14; ang = np.arange(NS) * 2 * np.pi / NS
        rr, cc = [], []
        out_col = lin(np.clip(np.median(skin_rgb(cl + np.array([0, sg * 0.006, 0.002])), 0), 0, 255))
        pink = lin([206, 132, 142])
        for i in range(len(bx)):
            a = unit(np.cross(Tg[i], [0, 0, 1.0])); a = a * np.sign(a[1] + 1e-9); b_ = np.cross(Tg[i], a); b_ = b_ * np.sign(b_[2] + 1e-9)
            d = np.cos(ang)[:, None] * a + np.sin(ang)[:, None] * b_
            rr.append(cen[i] + r[i] * d)
            inward = np.clip((-sg * d[:, 1]) * 0.8 + (-d[:, 2]) * 0.6, 0, 1)        # facing the slit / the inside -> pink
            cc.append(out_col * (1 - inward[:, None]) + pink * inward[:, None])
        V_, F_ = rings(rr, ends=[(0, cen[0]), (len(rr) - 1, cen[-1])])
        cc.append(out_col[None]); cc.append(out_col[None])
        fn_ = np.cross(V_[F_[:, 1]] - V_[F_[:, 0]], V_[F_[:, 2]] - V_[F_[:, 0]]); ct = V_[F_].mean(1)
        ax_ = cen[np.clip(np.arange(len(F_)) // (2 * NS), 0, len(cen) - 1)]
        if ((fn_ * (ct - ax_)).sum(1)).mean() < 0: F_ = F_[:, ::-1]
        part(name, V_, F_, np.concatenate(cc), 'M_Mouth', jaw=np.full(len(V_), 0.0 if top else 1.0))
    # lip rolls disabled: the corner-tube cut gives clean edges (kept for reference)

    def sink(V, clear=0.0008):
        # move a rigid part straight back (-z) until it sits fully under the skin
        for k in range(40):
            d, i = TREE.query(V); s = ((V - BP[i]) * BN[i]).sum(1)
            if (s > -clear).sum() == 0: break
            V = V - np.array([0, 0, 0.001])
        return V

    def tube(name, path, radius, col, mat, jaw, nseg=14):
        path = np.asarray(path); T = np.gradient(path, axis=0); T = unit(T)
        rr = []
        for i, (pnt, t) in enumerate(zip(path, T)):
            a = unit(np.cross(t, [0, 1, 0])); b_ = np.cross(a, t)
            k = min(i, len(path) - 1 - i); r = radius * min(1, 0.35 + 0.65 * k / 3)
            ang = np.arange(nseg) * 2 * np.pi / nseg
            rr.append(pnt + r * (np.cos(ang)[:, None] * a + np.sin(ang)[:, None] * b_))
        V, F = rings(rr, ends=[(0, path[0]), (len(rr) - 1, path[-1])]); V = sink(V)
        fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); ctr = V[F].mean(1)
        pp = path[np.clip(np.searchsorted(np.arange(len(path)), np.arange(len(F)) // (2 * nseg)), 0, len(path) - 1)]
        if ((fn * (ctr - pp)).sum(1)).mean() < 0: F = F[:, ::-1]
        part(name, V, F, col, mat, jaw=np.full(len(V), float(jaw)))
        QAr.append(inside_report(name, V, -0.0005))

    gx = np.linspace(-0.066, 0.066, 23)
    tube('Gum_Upper', np.c_[gx * 0.95, YEx(gx) + 0.0075, ZCx(gx) - 0.012], 0.0055, lin([206, 112, 124]), 'M_Mouth', 0)
    tube('Gum_Lower', np.c_[gx * 0.88, YEx(gx) - 0.0160, ZCx(gx) - 0.0175], 0.0050, lin([206, 112, 124]), 'M_Mouth', 1)

    def tooth(name, root, tip, wx, wz, jaw):
        root = np.asarray(root, float); tip = np.asarray(tip, float); ax = tip - root; nv = unit(ax)
        u = unit(np.cross([0, 0, 1.0], nv)); v = np.cross(nv, u); ang = np.arange(20) * 2 * np.pi / 20
        rr = [root + t * ax + sc * (wx * np.cos(ang)[:, None] * u + wz * np.sin(ang)[:, None] * v)
              for t, sc in [(0.0, 0.75), (0.15, 0.95), (0.35, 1.0), (0.55, 0.92), (0.75, 0.72), (0.9, 0.45), (0.98, 0.18)]]
        V, F = rings(rr, ends=[(0, root), (len(rr) - 1, tip)]); V = sink(V)
        fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); ctr = V[F].mean(1)
        axp = root + np.clip(((ctr - root) @ ax) / (ax @ ax), 0, 1)[:, None] * ax
        if ((fn * (ctr - axp)).sum(1)).mean() < 0: F = F[:, ::-1]
        part(name, V, F, lin([244, 236, 218]), 'M_Teeth', jaw=np.full(len(V), float(jaw)))
        QAr.append(inside_report(name, V, -0.0005))

    for sx, L in ((1, 'L'), (-1, 'R')):
        for k, (x0, ln, wd) in enumerate(((0.046, 0.0105, 0.0042), (0.016, 0.0060, 0.0036))):
            x = sx * x0; y0 = YEx(x) + 0.006; z0 = ZCx(x) - 0.010
            tooth(f'Tooth_Upper_{k + 1}_{L}', (x, y0, z0), (x * 0.99, y0 - ln, z0 + 0.0015), wd, wd * 0.9, 0)
        for k, (x0, ln, wd) in enumerate(((0.036, 0.0075, 0.0036), (0.012, 0.0050, 0.0031))):
            x = sx * x0; y0 = YEx(x) - 0.0150; z0 = ZCx(x) - 0.0125
            tooth(f'Tooth_Lower_{k + 1}_{L}', (x, y0, z0), (x * 0.99, y0 + ln, z0 + 0.001), wd, wd * 0.9, 1)

    # tongue: rings along z on the cavity floor, rounded tip, central groove
    zt = ZC[len(ZC) // 2] + 0.006; y_floor = YE[len(YE) // 2] - CFG['mouth'].get('tongue_drop', 0.023)     # tongue tip close behind the lower teeth
    ang = np.arange(40) * 2 * np.pi / 40; ca, sa = np.cos(ang), np.sin(ang); rr = []; tz = []
    for z, wdt, h in [(zt - 0.120, .022, .007), (zt - 0.100, .030, .009), (zt - 0.080, .034, .010), (zt - 0.060, .034, .010),
                      (zt - 0.042, .031, .009), (zt - 0.030, .026, .008), (zt - 0.023, .019, .006), (zt - 0.019, .011, .0045), (zt - 0.017, .005, .0025)]:
        wdt *= CFG['mouth'].get('tongue_scale', 1.0); h *= CFG['mouth'].get('tongue_scale', 1.0)
        x = wdt * ca; groove = -0.0018 * np.exp(-(x / (0.25 * wdt)) ** 2) * np.maximum(sa, 0) ** 3
        rr.append(np.c_[x, y_floor + 0.004 + h + sa * h + groove, np.full(40, z)]); tz.append(z)
    V, F = rings(rr, ends=[(0, [0, y_floor + 0.004 + 0.007, zt - 0.123]), (len(rr) - 1, [0, y_floor + 0.0065, zt - 0.0162])])
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); ctr = V[F].mean(1)
    if ((fn * (ctr - np.c_[np.zeros(len(ctr)), np.full(len(ctr), y_floor + 0.012), ctr[:, 2]])).sum(1)).mean() < 0: F = F[:, ::-1]
    part('Tongue', V, F, lin([226, 120, 128]), 'M_Tongue', jaw=np.ones(len(V)))
    QAr.append(inside_report('Tongue', V, -0.0005))
    meta['mouth'] = dict(tongue_z=[float(tz[0]), float(tz[-1])], tongue_y=float(y_floor + 0.01), lip_y_center=float(YE[len(YE) // 2]),
                         crease_z_center=float(zt), corner_x=XC, corner_z=float(ZC[0]), corner_y=float(YE[0]))
    meta['jaw_hinge'] = [0.0, float(YE[len(YE) // 2] + 0.022), float(zt - 0.165)]
else:
    _o = CFG['mouth']['open']; meta['mouth'] = dict(tongue_z=_o['tongue_z'], tongue_y=_o['tongue_y'], lip_y_center=_o['lip_y'], crease_z_center=_o['crease_z'], corner_x=_o['corner'][0], corner_z=_o['corner'][2], corner_y=_o['corner'][1])
    meta['jaw_hinge'] = _o['hinge']
    np.savez(WORK / 'face_jaw.npz')
    if CFG['mouth'].get('prebuilt'):      # source GLB already carries gums / teeth / tongue / lining as separate meshes: carry them over unchanged
        _gs, _bs = read(SRC); _ln = np.array(sorted(_o['line'])); _hz = _o['hinge'][2]
        for _nd in _gs['nodes']:
            _nm = _nd.get('name', '')
            if 'mesh' not in _nd or not (('Gum' in _nm) or _nm.startswith(('Tooth', 'Tongue', 'Mouth_Interior_Lining'))): continue
            _pr = _gs['meshes'][_nd['mesh']]['primitives'][0]
            _V = acc(_gs, _bs, _pr['attributes']['POSITION']).astype(float) + np.array(_nd.get('translation', [0, 0, 0]), float)
            _F = acc(_gs, _bs, _pr['indices']).reshape(-1, 3).astype(np.int64)
            _bc = _gs['materials'][_pr['material']]['pbrMetallicRoughness'].get('baseColorFactor', [1, 1, 1, 1])
            _col = acc(_gs, _bs, _pr['attributes']['COLOR_0']).astype(float) if 'COLOR_0' in _pr['attributes'] else np.array(_bc, float)
            if _col.ndim == 2 and _col.max() > 1.5: _col = _col / 65535.0
            _mat = 'M_Teeth' if _nm.startswith('Tooth') else 'M_Tongue' if _nm == 'Tongue' else 'M_Mouth'
            if 'Upper' in _nm and _nm != 'Mouth_Interior_Lining': _jw = np.zeros(len(_V))
            elif _nm == 'Mouth_Interior_Lining':
                _yl = np.interp(_V[:, 2], _ln[:, 0], _ln[:, 1]); _jw = np.clip((_yl - _V[:, 1]) / 0.012 + 0.5, 0, 1) * np.clip((_V[:, 2] - (_hz - 0.05)) / 0.06, 0, 1)
            else: _jw = np.ones(len(_V))
            part(_nm, _V, _F, _col, _mat, jaw=_jw)
        print('prebuilt mouth parts', len(PARTS))


# ======================= write merged GLB
MATS = {'M_Eye': dict(rough=0.08, metal=0.0), 'M_EyeSocket': dict(rough=0.55, metal=0.0), 'M_Eyelid': dict(rough=0.6, metal=0.0),
        'M_Mouth': dict(rough=0.5, metal=0.0), 'M_Teeth': dict(rough=0.3, metal=0.0), 'M_Tongue': dict(rough=0.42, metal=0.0)}
g = json.loads(json.dumps(gb)); data = bytearray(bb)
g['nodes'] = [g['nodes'][0]]   # multi-part sources: drop orphan source part nodes (stale accessors break Blender import)
mi = {}
for k, m in MATS.items():
    g['materials'].append({'name': k, 'pbrMetallicRoughness': {'baseColorFactor': [1, 1, 1, 1], 'metallicFactor': m['metal'], 'roughnessFactor': m['rough']},
                           'doubleSided': k in ('M_Eyelid', 'M_Mouth', 'M_EyeSocket')})
    mi[k] = len(g['materials']) - 1
body_node = 0; children = [body_node]
extra = {}
for P_ in PARTS:
    V = P_['V']; F = P_['F']
    N = vnormals(V, F)
    attrs = {'POSITION': add_acc(g, data, V.astype(np.float32), 5126, 'VEC3', True), 'NORMAL': add_acc(g, data, N.astype(np.float32), 5126, 'VEC3'),
             'COLOR_0': add_acc(g, data, P_['C'].astype(np.float32), 5126, 'VEC4')}
    ind = add_acc(g, data, F.astype(np.uint32).ravel(), 5125, 'SCALAR', target=34963)
    g['meshes'].append({'name': P_['name'], 'primitives': [{'attributes': attrs, 'indices': ind, 'material': mi[P_['mat']]}]})
    node = {'name': P_['name'], 'mesh': len(g['meshes']) - 1}
    if P_['t'] is not None: node['translation'] = [float(v) for v in P_['t']]
    g['nodes'].append(node); children.append(len(g['nodes']) - 1)
    if 'jaw' in P_: extra[P_['name']] = P_['jaw']
g['nodes'].append({'name': f'{NAME}', 'children': children})
g['scenes'] = [{'name': f'{NAME}', 'nodes': [len(g['nodes']) - 1]}]; g['scene'] = 0
write(WORK / 'hero_face.glb', g, data)
np.savez(WORK / 'face_jaw.npz', **extra)
jdump(meta, WORK / 'face_meta.json')
tri = {P_['name']: int(len(P_['F'])) for P_ in PARTS}
jdump(dict(parts=tri, part_triangles=sum(tri.values()), inside=QAr), QA / 'face_parts.json')
for r in QAr: print(r)
print('parts', len(PARTS), 'tris', sum(tri.values()))
