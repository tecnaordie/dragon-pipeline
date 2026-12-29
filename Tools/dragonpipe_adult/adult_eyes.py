"""Eyes of finished adults: crisp eyeball texture, eyelids that look like skin (scales, fold lines, a real lid seam), eyeballs that fill their
opening, lids that rest outside the opening and meet in it. Game GLB only, all LODs, same bones and clips.
Small atlas islands are moved (whole pixels, no resampling) to free one 1024x512 block: eyeball 512, four lids 256 each.
usage: py adult_eyes.py <species> <in.glb> <out.glb> [key=value ...]"""
import os, sys, io, json, pathlib
os.environ.setdefault('DRAGONPIPE_SPECIES', 'dragon_j_adult')
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path.insert(0, str(HERE.parent/'dragonpipe'))
from glbskin import GlbRig, qmat
from mh_common import read, write, acc, add_view
from rigposes import rot, quat, unit
PAR = dict(refit=0, half=50, gap=.0025, line=.36, fold=.6, cuff=1, fill=0, white=0, top=.05, bottom=.05, seam=1., grain=1.)
SPECIES = dict(dragon_j_adult=dict(fill=1), dragon_e_adult_v3=dict(refit=1, fill=.4, white=1.5), dragon_b_adult_v3=dict(white=1.5, cuff=0), dragon_i_adult=dict(cuff=0), dragon_d_adult=dict(cuff=0), dragon_a_adult=dict(cuff=0), dragon_c_adult=dict(cuff=0), dragon_h_adult_v3=dict(refit=1, fill=1), dragon_g_adult=dict(cuff=0, grain=.5, fill=0))
RW, RH, S = 1024, 512, 4096


def image(g, b, i):
    v = g['bufferViews'][g['images'][i]['bufferView']]; return np.asarray(Image.open(io.BytesIO(b[v.get('byteOffset', 0):v.get('byteOffset', 0)+v['byteLength']])).convert('RGB')).copy()


def compact(g, b, new):
    """new {bufferView: bytes}; drops unreferenced views and accessors"""
    use = set(); A = {}
    def a_(i): use.add(i); return i
    for m in g['meshes']:
        for p in m['primitives']: [a_(i) for i in (*p['attributes'].values(), p['indices'])]
    for x in g['animations']: [a_(s[k]) for s in x['samplers'] for k in ('input', 'output')]
    for s in g['skins']: a_(s['inverseBindMatrices'])
    order = sorted(use); A = {o: n for n, o in enumerate(order)}; g['accessors'] = [g['accessors'][o] for o in order]
    for m in g['meshes']:
        for p in m['primitives']: p['attributes'] = {k: A[i] for k, i in p['attributes'].items()}; p['indices'] = A[p['indices']]
    for x in g['animations']:
        for s in x['samplers']: s['input'], s['output'] = A[s['input']], A[s['output']]
    for s in g['skins']: s['inverseBindMatrices'] = A[s['inverseBindMatrices']]
    refs = sorted({a['bufferView'] for a in g['accessors']} | {i['bufferView'] for i in g['images']}); V = {}; out = bytearray(); views = []
    for r in refs:
        v = dict(g['bufferViews'][r]); raw = new.get(r) or bytes(b[v.get('byteOffset', 0):v.get('byteOffset', 0)+v['byteLength']]); out.extend(b'\0'*(-len(out) % 4)); v.update(byteOffset=len(out), byteLength=len(raw)); out.extend(raw); V[r] = len(views); views.append(v)
    g['bufferViews'] = views
    for x in (*g['accessors'], *g['images']): x['bufferView'] = V[x['bufferView']]
    g['buffers'] = [dict(byteLength=len(out))]; return out


def free_block(tris, eye):
    """tris: list of (uv px per mesh, faces, eye mask). Returns (x, y) of the block and per-mesh vertex shifts; island moves as (mask box, dx, dy)."""
    occ = Image.new('L', (S, S), 0); d = ImageDraw.Draw(occ)
    for uv, F, e in tris:
        for t in F[~e[F].any(1)]: d.polygon([tuple(uv[i]) for i in t], fill=1, outline=1)
    occ = ndi.binary_dilation(np.asarray(occ) > 0, iterations=4); lab, n = ndi.label(occ, np.ones((3, 3))); box = ndi.find_objects(lab); big = np.array([max(b[0].stop-b[0].start, b[1].stop-b[1].start) for b in box])
    best = None
    for y in range(8, S-RH-8, 64):
        for x in range(8, S-RW-8, 64):
            ids = np.unique(lab[y:y+RH:3, x:x+RW:3]); ids = ids[ids > 0]; c = (big[ids-1].max() if len(ids) else 0, len(ids))
            if best is None or c < best[0]: best = (c, x, y)
    _, x, y = best; ids = np.unique(lab[y:y+RH, x:x+RW]); ids = sorted(ids[ids > 0], key=lambda i: -big[i-1]); full = occ.copy(); full[y-2:y+RH+2, x-2:x+RW+2] = True; moves = {}
    print('block', x, y, 'islands to move', len(ids), 'largest px', best[0][0], flush=True)
    full[:4] = full[-4:] = True; full[:, :4] = full[:, -4:] = True
    for i in ids:
        sl = box[i-1]; h, w = sl[0].stop-sl[0].start+2, sl[1].stop-sl[1].start+2; I = np.zeros((S+1, S+1), np.int32); np.cumsum(np.cumsum(full, 0, dtype=np.int32), 1, out=I[1:, 1:]) if i == ids[0] or stale else None
        if i != ids[0] and not stale: I = keepI
        E = (I[h:, w:]-I[:-h, w:]-I[h:, :-w]+I[:-h, :-w]) == 0; assert E.any(), 'no room'; yy, xx = np.unravel_index(E.argmax(), E.shape)
        full[yy:yy+h, xx:xx+w] = True; keepI = I; stale = True; moves[int(i)] = (sl, int(xx+1-sl[1].start), int(yy+1-sl[0].start))
    return x, y, lab, moves


def raster(P, uv, F, c, ax):
    """what the eye centre sees: skin uv on an (angle up, angle side) grid, half degree"""
    st = np.radians(.5); na, ng = 400, 340; best = np.full((na, ng), -1.); U = np.zeros((na, ng, 2)); D = P-c; r = np.linalg.norm(D, axis=1); d = D/r[:, None]; a = np.arctan2(d @ ax[2], d @ ax[1])/st+na/2; q = np.arcsin(np.clip(d @ ax[0], -1, 1))/st+ng/2
    for t in F:
        A, B, C = [np.array([a[i], q[i]]) for i in t]
        if max(A[0], B[0], C[0])-min(A[0], B[0], C[0]) > 90: continue
        lo = np.floor(np.minimum(np.minimum(A, B), C)).astype(int).clip(0); hi = np.ceil(np.maximum(np.maximum(A, B), C)).astype(int)+1; hi = np.minimum(hi, (na, ng))
        if (hi <= lo).any(): continue
        den = (B[0]-A[0])*(C[1]-A[1])-(B[1]-A[1])*(C[0]-A[0])
        if abs(den) < 1e-9: continue
        yy, xx = np.mgrid[lo[0]:hi[0], lo[1]:hi[1]]; v = ((yy-A[0])*(C[1]-A[1])-(xx-A[1])*(C[0]-A[0]))/den; w = ((B[0]-A[0])*(xx-A[1])-(B[1]-A[1])*(yy-A[0]))/den; ins = (v >= -.01) & (w >= -.01) & (v+w <= 1.01); u = 1-v-w
        rr = u*r[t[0]]+v*r[t[1]]+w*r[t[2]]; z = best[lo[0]:hi[0], lo[1]:hi[1]]; ok = ins & (rr > z); z[ok] = rr[ok]
        U[lo[0]:hi[0], lo[1]:hi[1]][ok] = (u[..., None]*uv[t[0]]+v[..., None]*uv[t[1]]+w[..., None]*uv[t[2]])[ok]
    return best, U


def cuffs(m, dom_eye, cen):
    """faces of the small separate socket-cuff shell of each eye: {side: face mask}"""
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    _, w = np.unique(np.round(m['P'], 6), axis=0, return_inverse=True); w = w.ravel(); n = w.max()+1; E = np.r_[m['F'][:, :2], m['F'][:, 1:]]; _, l = connected_components(coo_matrix((np.ones(len(E)), (w[E[:, 0]], w[E[:, 1]])), shape=(n, n)), directed=False); lf = l[w][m['F'][:, 0]]; cnt = np.bincount(lf, minlength=l.max()+1); big = cnt.argmax(); out = {}
    small = (lf != big) & (cnt[lf] < 150) & ~dom_eye[m['F']].any(1); mid = m['P'][m['F']].mean(1)
    dd = {q: (np.bincount(lf, np.linalg.norm(mid-c, axis=1)/r, len(cnt))/np.maximum(cnt, 1))[lf] for q, (c, r) in cen.items()}
    for q in cen: o = 'R' if q == 'L' else 'L'; out[q] = small & (dd[q] < 1.5) & (dd[q] < dd[o])
    return out


def refit_ball(rim, c, w, half, gap):
    """deeper, larger ball through the rim: half = opening half angle seen from the ball centre"""
    m = rim.mean(0); flat = (rim-m)-((rim-m) @ w)[:, None]*w; R = np.percentile(np.linalg.norm(flat, axis=1), 70); best = None
    for h in np.linspace(R/np.tan(np.radians(half)), R/np.tan(np.radians(half-22)), 12):
        for dz in np.linspace(-.01, .01, 9):
            for dx in np.linspace(-.006, .006, 5):
                side = unit(np.cross((0, 1, 0), w)); cc = m-w*(h+dz)+side*dx; q = np.linalg.norm(rim-cc, axis=1); r = np.percentile(q, 6)-gap; s = np.abs(q-gap-r).mean()+.02*abs(h*np.tan(np.radians(half))/R-1)*R
                if best is None or s < best[0]: best = (s, cc, r)
    return best[1], float(best[2])


def ball_texture(C, n=512):
    y, x = (np.mgrid[:n, :n]+.5)/n*2-1; rr = np.hypot(x, y); t = np.minimum(rr, 1)*np.pi; pp = np.arctan2(-y, x); IR, PR = C.get('iris_rad', .66), C.get('pupil_rad', .37); X = np.clip(t/IR, 0, 1)
    sm = lambda e0, e1, v: (lambda k: k*k*(3-2*k))(np.clip((v-e0)/(e1-e0), 0, 1))
    fib = .45*np.sin(pp*37+1.3)+.3*np.sin(pp*61+2.1+3*X)+.25*np.cos(pp*23+X*9)+.25*np.sin(pp*97+X*14)
    B, D, G = (np.array(C[k], float) for k in ('iris_rgb', 'iris_delta', 'iris_glow')); iris = (B-D*X[..., None])*(1+.13*fib*sm(.45, .7, X))[..., None]
    gl = (np.clip(1-(t-PR)/.10, 0, 1)*.35)[..., None]; iris = iris*(1-gl)+G*gl; iris *= (1-.72*sm(.80, 1., X))[..., None]
    scl = np.array([236, 229, 216.])*(1-.35*sm(.75, 1.5, t))[..., None]; k = sm(IR-.02, IR+.025, t)[..., None]; col = iris*(1-k)+scl*k
    wd = {'round': 1., 'slit': .30}[C['pupil_shape']]; e = t*np.hypot(np.cos(pp)/wd, np.sin(pp)); k = 1-sm(PR-.02, PR+.02, e)[..., None]; col = col*(1-k)+np.array([12, 8, 7.])*k
    vx, vy = np.sin(t)*np.cos(pp), np.sin(t)*np.sin(pp)
    for ox, oy, rad in ((-.20, .24, .075), (.17, -.20, .032)): k = 1-sm(rad-.012, rad+.012, np.hypot(vx-ox, vy-oy)+(t > 1.5)*9)[..., None]; col = col*(1-k)+255*k
    return col


def main(sp, src, dst, o):
    fm = json.loads((ROOT/f'work/{sp}/_work/face_meta.json').read_text())['eyes']; rims = np.load(ROOT/f'work/{sp}/_work/face_rims.npz'); C = json.loads((HERE.parent/f'dragonpipe/species/{sp}.json').read_text())
    G = GlbRig(src); g, b = read(src); b = bytearray(b); ix = {n: i for i, n in enumerate(G.jnames)}; rest = np.stack([np.linalg.inv(m) for m in G.ibm]); mesh = {}
    for nm, m in G.meshes.items():
        at = g['meshes'][g['nodes'][m['node']]['mesh']]['primitives'][0]['attributes']; mesh[nm] = dict(m, uv=acc(g, b, at['TEXCOORD_0']).astype(float).copy(), N=acc(g, b, at['NORMAL']).astype(float).copy(), at=at, dom=m['J'][np.arange(len(m['P'])), m['W'].argmax(1)], P=m['P'].copy())
    eyeb = [ix[f'{k}_{q}'] for k in ('eye', 'eyelid_upper', 'eyelid_lower') for q in 'LR']; px = next(k for k in mesh if k.endswith('_Proxy')); maps = [image(g, b, i) for i in range(3)]; order = [i['name'].rsplit('_', 1)[1] for i in g['images']]; mb, mo, mn = (maps[order.index(k)] for k in ('basecolor', 'orm', 'normal'))
    x0, y0, lab, moves = free_block([(m['uv']*S, m['F'], np.isin(m['dom'], eyeb)) for m in mesh.values()], eyeb); src_maps = [m.copy() for m in maps]; shift = {i: (dx, dy) for i, (_, dx, dy) in moves.items()}
    dome = np.isin(np.arange(len(G.jnames)), eyeb); dark = []; lids = {}; bone_move = {}; patches = []; cu = {n: cuffs(m, dome[m['dom']], {q: (np.array(fm[q]['center']), fm[q]['radius']) for q in 'LR'}) for n, m in mesh.items()}; print('cuff tris', {n[-5:]: [int(v.sum()) for v in c.values()] for n, c in cu.items()})
    for q in 'LR':
        e = fm[q]; c, r = np.array(e['center']), e['radius']; ax = [np.array(e[k]) for k in ('lid_axis_right', 'lid_fwd', 'lid_up')]; rim = rims[f'eye_{q}'] if f'eye_{q}' in rims.files else rims[next(k for k in rims.files if k.startswith('eye') and q in k)]; c2, r2 = c, r
        if o['refit']: c2, r2 = refit_ball(rim, c, unit(rim.mean(0)-c), o['half'], o['gap']); print(q, 'ball', (r*1000).__round__(1), '->', round(r2*1000, 1), 'mm, moved', ((c2-c)*1000).round(1), 'rim gap', (np.percentile(np.linalg.norm(rim-c2, axis=1)-r2, [0, 50, 100])*1000).round(1))
        k = r2/r; gaze = np.array(e['gaze'])
        if o['refit']: gaze = unit(gaze)
        for m in mesh.values():
            v = np.isin(m['dom'], [ix[f'{n}_{q}'] for n in ('eye', 'eyelid_upper', 'eyelid_lower')]); m['P'][v] = c2+(m['P'][v]-c)*k
        ang = lambda P: (lambda d: (np.arctan2(d @ ax[2], d @ ax[1]), np.arcsin(np.clip(d @ ax[0], -1, 1))))((P-c2)/np.linalg.norm(P-c2, axis=1)[:, None])
        M = mesh[px]; near = np.linalg.norm(M['P']-c2, axis=1) < 3.2*r2; skin = near & ~np.isin(M['dom'], eyeb); F = M['F'][skin[M['F']].all(1) & ~cu[px][q]]; cen = M['P'][F].mean(1); fn = np.cross(M['P'][F[:, 1]]-M['P'][F[:, 0]], M['P'][F[:, 2]]-M['P'][F[:, 0]]); F = F[((fn*(cen-c2)).sum(1) > 0)]
        ra, rg = ang(rim); poly = Image.new('L', (340, 400), 0); st = np.radians(.5); ImageDraw.Draw(poly).polygon([(float(g_/st+170), float(a_/st+200)) for a_, g_ in zip(ra, rg)], fill=1); op = np.asarray(poly) > 0
        hit, U = raster(M['P'], M['uv']*S, F, c2, ax)
        if not o['cuff']: op = hit < 0; l_, _ = ndi.label(op[60:340, 40:300]); op = np.zeros_like(op); op[60:340, 40:300] = l_ == l_[140, 130]       # prebuilt eye hole, its rim file is only a sliver
        poke = (hit > 0) & (hit < r2) & ~ndi.binary_dilation(op, iterations=3); poke[:80] = poke[-80:] = False; poke[:, :50] = poke[:, -50:] = False; print(q, 'opening deg up', ((np.flatnonzero(op.any(1))[[0, -1]]-200)*.5).tolist(), 'side', ((np.flatnonzero(op.any(0))[[0, -1]]-170)*.5).tolist(), 'ball pokes through skin cells', int(poke.sum()))
        if o['refit']:                                                             # socket cuff hugs the new ball
            for m in mesh.values():
                a, ga = ang(m['P']); d = np.linalg.norm(m['P']-c2, axis=1); v = ~np.isin(m['dom'], eyeb) & (d < r2*1.03) & (d > .3*r2) & (np.abs(a) < 1.4) & (((m['P']-c2) @ ax[1]) > 0)
                m['P'][v] = c2+(m['P'][v]-c2)/d[v, None]*(r2*1.03)
        rows = np.arange(400)[:, None]; col = op.any(0); tp = np.where(col, np.where(op, rows, -1).max(0), 0).astype(float); bt = np.where(col, np.where(op, rows, 999).min(0), 0).astype(float); xs = np.arange(340); cc = np.flatnonzero(col); tp = ndi.gaussian_filter1d(np.interp(xs, cc, tp[cc]), 4); bt = ndi.gaussian_filter1d(np.interp(xs, cc, bt[cc]), 4)
        mc = int(np.median(cc)); near_c = np.arange(max(cc[0], mc-50), min(cc[-1], mc+50)); top, bot = np.radians([min((np.percentile(tp[near_c], 92)-200)*.5, 80), max((np.percentile(bt[near_c], 8)-200)*.5, -70)]); print(q, 'lids rest at deg', np.degrees([top, bot]).round(0)); line = bot+o['line']*(top-bot)
        ok = (hit > 0) & ~ndi.binary_dilation(op, iterations=2); near_i = ndi.distance_transform_edt(~ok, return_distances=False, return_indices=True); uv = U[near_i[0], near_i[1]]; ix_ = np.clip(np.rint(uv).astype(int), 0, S-1); colr = src_maps[order.index('basecolor')][ix_[..., 1], ix_[..., 0]].astype(float); orm = src_maps[order.index('orm')][ix_[..., 1], ix_[..., 0]].astype(float)
        blur = np.stack([ndi.gaussian_filter(colr[..., j]*ok, 14)/np.maximum(ndi.gaussian_filter(ok.astype(float), 14), 1e-3) for j in range(3)], -1); lum = colr.mean(-1); det = np.clip(lum/np.maximum(np.stack([ndi.gaussian_filter(colr[..., j], 5) for j in range(3)], -1).mean(-1), 1), .72, 1.3); rough = float(np.clip(np.median(orm[..., 1][ok]), 120, 225)); metal = float(np.median(orm[..., 2][ok]))
        skinr = ndi.gaussian_filter(hit[near_i[0], near_i[1]], 2)
        far_ = ndi.distance_transform_edt(~op); ref = np.median(colr[ok & (far_ > 16) & (far_ < 60)], 0); cy, cx = (y0+30, x0+30) if q == 'L' else (y0+30, x0+482); dark.append((cy, cx, ref*.45, rough))
        for n_, m in mesh.items(): m['uv'][np.unique(m['F'][cu[n_][q]])] = (cx/S, cy/S)      # socket cuff: plain shaded skin (its own texels held eye-white of the source)
        if o['white']:                                                             # sclera of the source model still painted on the skin at the eye corners
            from scipy.spatial import cKDTree
            im = Image.new('L', (S, S), 0); dr_ = ImageDraw.Draw(im); Fs = M['F'][~np.isin(M['dom'], eyeb)[M['F']].any(1)]; dm = cKDTree(rim).query(M['P'][Fs].mean(1))[0]
            for t_ in Fs[dm < .45*r2]: dr_.polygon([tuple(M['uv'][i]*S) for i in t_], fill=1, outline=1)
            msk = np.asarray(im) > 0; tex = src_maps[order.index('basecolor')]; px_ = tex[msk].astype(float); L_ = px_.mean(1); k_ = np.clip((L_-o['white']*ref.mean())/(.25*ref.mean()), 0, 1); print(q, 'old eye-white texels painted over', int((k_ > .5).sum()), 'of', len(k_), 'skin', ref.round()); tex[msk] = np.rint(px_*(1-k_[:, None])+ref*.8*k_[:, None]).astype(np.uint8); mb[msk] = tex[msk]
        for n, which in enumerate(('upper', 'lower')):
            bi = ix[f'eyelid_{which}_{q}']; v = M['dom'] == bi; a, ga = ang(M['P'][v]); d = np.linalg.norm(M['P'][v]-c2, axis=1); mid = np.abs(ga) < .8; sg = 1 if which == 'upper' else -1; oa = e['opening_alpha']; e0 = oa[1]+.09 if which == 'upper' else oa[0]-.09; span = abs(e0-(.5*sum(oa)-.05))+.30
            tgt = (top+o['top']) if which == 'upper' else (bot-o['bottom']); dl = tgt-e0; closed = line-.02 if which == 'upper' else line+.10*sg*-1
            long = max(span, abs(tgt-closed)+.35)
            # sign of a rotation about the lid axis in this angle frame
            tst = ang((c2+ax[1]*r2)[None])[0][0]; pos = ang((c2+(rot(ax[0], 5) @ ax[1])*r2)[None])[0][0]; s_ax = np.sign(pos-tst); Rr = rot(ax[0], np.degrees(dl)*s_ax)
            for m in mesh.values():
                w = m['dom'] == bi; m['P'][w] = c2+(m['P'][w]-c2) @ Rr.T; m['N'][w] = m['N'][w] @ Rr.T
                a2, g2 = ang(m['P'][w]); t = np.clip((((a2-tgt)*sg+1.) % (2*np.pi)-1.)/span, 0, 1); d2 = np.linalg.norm(m['P'][w]-c2, axis=1); a3 = tgt+sg*t*long
                if o['fill']:
                    lim = np.min([ndi.map_coordinates(skinr, [np.clip((a3+fr*(closed-tgt))/st+200, 0, 399), np.clip(g2/st+170, 0, 339)], order=1) for fr in (0, .25, .5, .75, 1)], 0)-.0015; s01 = lambda x: (lambda x: x*x*(3-2*x))(np.clip(x, 0, 1)); gc = (cc[0]+cc[-1])/2*st-170*st; hw = (cc[-1]-cc[0])/2*st
                    grow = np.maximum(s01((t*long-.08)/max(.45*abs(tgt-closed), .15)), s01((np.abs(g2-gc)/hw-.55)/.4)); d2 = d2+o['fill']*grow*np.clip(lim-d2, 0, .22*r2)
                m['P'][w] = c2+d2[:, None]*(np.cos(g2)[:, None]*(np.cos(a3)[:, None]*ax[1]+np.sin(a3)[:, None]*ax[2])+np.sin(g2)[:, None]*ax[0]); slot = (0 if q == 'L' else 1, n); m['uv'][w] = np.c_[(x0+512+256*slot[0]+6+244*np.clip((g2+1.45)/2.9, 0, 1))/S, (y0+256*slot[1]+6+244*t)/S]
            # texture: rows = distance from the free edge, columns = side angle
            T_, GA = np.mgrid[:256, :256].astype(float); T_ = np.clip((T_-6)/244, 0, 1)*long; GA = np.clip((GA-6)/244, 0, 1)*2.9-1.45; al = closed+sg*T_; gi = np.clip(GA/st+170, 0, 339); edge = np.interp(gi, xs, tp if which == 'upper' else bt); edge = (edge-200)*st; fd = lambda x: .3-np.abs(x % .6-.3); mir = edge+sg*(.05+fd(np.abs(edge-al)))
            smp = lambda A, ang_, cub=1: ndi.map_coordinates(A, [np.clip(ang_/st+200, 0, 399), gi], order=cub, mode='nearest'); base = ref*.65+.35*np.stack([ndi.gaussian_filter(smp(blur[..., j], edge+sg*.12), (0, 10)) for j in range(3)], -1); D = 1+(smp(det, mir)-1)*o['grain']
            f = np.clip((al-line)/np.where(np.abs(edge-line) < .06, .06*sg, edge-line), -1, 2.5); dist = np.abs(al-line)
            seam = np.exp(-(dist/.030)**2)*.72+np.exp(-(dist/.12)**2)*.22; h = .9*(D-1)*.5
            folds = np.zeros_like(f)
            for p_, w_, k_ in (((.42, .050, .8), (.68, .045, 1.), (.88, .04, .7)) if which == 'upper' else ((.45, .07, .7), (.78, .06, .9))): folds += k_*np.exp(-((f+.05*np.sin(GA*3+p_*9)-p_)/w_)**2)
            sh = (1-np.clip(seam*o['seam'], 0, .9))*(1-.30*o['fold']*np.clip(folds, 0, 1))*(1-.22*np.exp(-((f-1)/.12)**2)); out = base*D[..., None]*sh[..., None]
            H = 5.*(h-.55*o['fold']*folds-1.1*np.exp(-(dist/.035)**2)*o['seam']); H = ndi.gaussian_filter(H, .8); dy, dx = np.gradient(H); nr = np.stack([-dx, dy, np.ones_like(dx)*1.6], -1); nr /= np.linalg.norm(nr, axis=-1)[..., None]
            ys, xs_ = y0+256*slot[1], x0+512+256*slot[0]; patches.append((slice(ys, ys+256), slice(xs_, xs_+256), out, np.stack([255*np.clip(.55+.45*sh, 0, 1), np.full_like(sh, rough), np.full_like(sh, metal)], -1), (nr*.5+.5)*255))
            lids[bi] = (np.degrees(closed-tgt)*s_ax, ax[0], c2)
        for m in mesh.values():
            w = m['dom'] == ix['eye_'+q]; d = unit3(m['P'][w]-c2); up = np.array([0, 1., 0]); gu = unit(np.cross(up, gaze)); gv = np.cross(gaze, gu); th = np.arccos(np.clip(d @ gaze, -1, 1)); ph = np.arctan2(d @ gv, d @ gu); R = th/np.pi*250; m['uv'][w] = np.c_[(x0+256+R*np.cos(ph))/S, (y0+256-R*np.sin(ph))/S]
        for n in ('eye', 'eyelid_upper', 'eyelid_lower'): bone_move[ix[f'{n}_{q}']] = c2-c
    # atlas: move islands, then write the block
    for i, (sl, dx, dy) in moves.items():
        k = lab[sl] == i; to = (slice(sl[0].start+dy, sl[0].stop+dy), slice(sl[1].start+dx, sl[1].stop+dx))
        for A, B in zip(maps, src_maps): A[to][k] = B[sl][k]
    for n_, m in mesh.items():
        w = ~np.isin(m['dom'], eyeb); w[np.unique(m['F'][cu[n_]['L'] | cu[n_]['R']])] = False; p = np.clip(np.rint(m['uv'][w]*S).astype(int), 0, S-1); l = lab[p[:, 1], p[:, 0]]; sh = np.zeros((len(l), 2))
        for i, (dx, dy) in shift.items(): sh[l == i] = dx, dy
        m['uv'][w] += sh/S
    ball = ball_texture(C); mb[y0:y0+512, x0:x0+512] = np.clip(ball, 0, 255); mo[y0:y0+512, x0:x0+512] = (255, 26, 0); mn[y0:y0+512, x0:x0+512] = (128, 128, 255)
    for cy, cx, col_, ro in dark: mb[cy-28:cy+28, cx-28:cx+28] = np.rint(col_).astype(np.uint8); mo[cy-28:cy+28, cx-28:cx+28] = (150, int(ro), 0)
    for ys, xs_, cb, co, cn in patches: mb[ys, xs_], mo[ys, xs_], mn[ys, xs_] = (np.clip(np.rint(z), 0, 255).astype(np.uint8) for z in (cb, co, cn))
    # vertices
    def put(i, arr): a = g['accessors'][i]; off = g['bufferViews'][a['bufferView']].get('byteOffset', 0)+a.get('byteOffset', 0); arr = arr.astype(np.float32); b[off:off+arr.nbytes] = arr.tobytes(); a.update(min=arr.min(0).tolist(), max=arr.max(0).tolist()) if 'min' in a else None
    if not o['cuff']:
        for n, m in mesh.items():
            i = g['meshes'][g['nodes'][m['node']]['mesh']]['primitives'][0]['indices']; a = g['accessors'][i]; k = m['F'][~(cu[n]['L'] | cu[n]['R'])].ravel(); k = k.astype({5125: np.uint32, 5123: np.uint16}[a['componentType']]); off = g['bufferViews'][a['bufferView']].get('byteOffset', 0)+a.get('byteOffset', 0); b[off:off+k.nbytes] = k.tobytes(); a['count'] = len(k)
            for z in ('min', 'max'): a.pop(z, None)
    for m in mesh.values(): put(m['at']['POSITION'], m['P']); put(m['at']['TEXCOORD_0'], m['uv']); put(m['at']['NORMAL'], m['N'])
    # bones: new pivot, and lid travel scaled so that rest = outside the opening, closed = the seam
    ib = G.ibm.copy()
    for i, mv in bone_move.items():
        r0 = rest[i].copy(); r1 = r0.copy(); r1[:3, 3] += mv; ib[i] = np.linalg.inv(r1); pr = rest[G.jnames.index('head')]; lt = (np.linalg.inv(pr) @ r1)[:3, 3]; j = G.joints[i]; old = np.array(g['nodes'][j]['translation']); g['nodes'][j]['translation'] = lt.tolist(); q0 = qmat(np.array(g['nodes'][j].get('rotation', [0, 0, 0, 1.]), float))
        for an in g['animations']:
            for ch in an['channels']:
                if ch['target']['node'] != j: continue
                k = an['samplers'][ch['sampler']]['output']; v = acc(g, b, k).astype(float).copy()
                if ch['target']['path'] == 'translation': v += lt-old
                elif i in lids:
                    A = pr[:3, :3].T @ lids[i][1]; peak = max(peaks(G, i), key=abs)
                    for n in range(len(v)):
                        dq = qmat(v[n]) @ q0.T; an_ = np.degrees(np.arctan2((np.array([dq[2, 1]-dq[1, 2], dq[0, 2]-dq[2, 0], dq[1, 0]-dq[0, 1]]) @ A)/2, (np.trace(dq)-1)/2)); fr = np.clip(an_/peak, 0, 1.0); w = quat(rot(A, fr*lids[i][0]) @ q0); v[n] = w if n == 0 or w @ v[n-1] >= 0 else -w
                put(k, v)
        if i in lids: print(G.jnames[i], 'travel', round(float(lids[i][0]), 1), 'deg')
    put(g['skins'][0]['inverseBindMatrices'], ib.transpose(0, 2, 1).reshape(-1, 16)); new = {}
    for i, A in enumerate(maps): f = io.BytesIO(); Image.fromarray(A).save(f, 'PNG'); new[g['images'][i]['bufferView']] = f.getvalue()
    write(dst, g, compact(g, b, new)); print('wrote', dst, flush=True)


unit3 = lambda v: v/np.linalg.norm(v, axis=1)[:, None]
_pk = {}
def peaks(G, i):
    if i not in _pk:
        S0 = G._sample('blink', .18)[(G.joints[i], 'rotation')]; q0 = qmat(np.array(G.nodes[G.joints[i]].get('rotation', [0, 0, 0, 1.]), float)); dq = qmat(S0) @ q0.T; ax = np.array([dq[2, 1]-dq[1, 2], dq[0, 2]-dq[2, 0], dq[1, 0]-dq[0, 1]])/2; q = 'L' if G.jnames[i].endswith('L') else 'R'
        A = np.linalg.inv(G.ibm[G.jnames.index('head')])[:3, :3].T @ AXES[q]; _pk[i] = [np.degrees(np.arctan2(ax @ A, (np.trace(dq)-1)/2))]
    return _pk[i]


if __name__ == '__main__':
    sp, src, dst = sys.argv[1:4]; fm_ = json.loads((ROOT/f'work/{sp}/_work/face_meta.json').read_text())['eyes']; AXES = {q: np.array(fm_[q]['lid_axis_right']) for q in 'LR'}
    main(sp, src, dst, {**PAR, **SPECIES.get(sp, {}), **{k: float(v) for k, v in (x.split('=') for x in sys.argv[4:])}})




