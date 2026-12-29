"""Close every see-through gap of the face: a skirt from the open rim of each eye hole down to the eyeball, and from the lip rim to the mouth lining.
usage: py seal.py <model> <in.glb> <out.glb>"""
import sys, cv2, numpy as np
np.seterr(all="ignore")
from gfix import *


def one(k): return np.tile([k, 0, 0, 0], (1, 1))


def eye_sides(E, m, w, s, dom):
    """{side: (centre, radius, open edges of the skin/cuff around it)}"""
    lid = np.isin(dom, [E.ix[f'{k}_{q}'] for k in ('eye', 'eyelid_upper', 'eyelid_lower') for q in 'LR']); e = open_edges(w, m['F']); e = e[~lid[e].any(1)]; mw = (m['W']*np.array([n.startswith(('jaw', 'lip', 'tongue')) for n in E.G.jnames])[m['J']]).sum(1); L_ = loops(w, e); e = np.concatenate(L_) if len(L_) else e; lp = np.repeat(np.arange(len(L_)), [len(q) for q in L_]) if len(L_) else np.zeros(len(e), int); out = {}
    for q in 'LR':
        c, r = ball(E, m, q); d = np.linalg.norm(m['P'][e]-c, axis=2); k = (d < 1.75*r).all(1) & (mw[e] < .05).all(1); fr = np.bincount(lp, k)/np.maximum(np.bincount(lp), 1); k &= fr[lp] > .5; out[q] = (c, r, e[k]); e = e[~k]; lp = lp[~k]
    return out, e


def skirt(E, m, e, T, JT, WT, uv0, uv1, both=False):
    """quads rim edge (a, b) -> targets T[a], T[b]"""
    n = len(e); P = np.concatenate([m['P'][e[:, 0]], m['P'][e[:, 1]], T[:, 1], T[:, 0]]); J = np.concatenate([m['J'][e[:, 0]], m['J'][e[:, 1]], JT[:, 1], JT[:, 0]]); W = np.concatenate([m['W'][e[:, 0]], m['W'][e[:, 1]], WT[:, 1], WT[:, 0]])
    i = np.arange(n); F = np.r_[np.c_[i+n, i, i+3*n], np.c_[i+n, i+3*n, i+2*n]]; uv = np.r_[np.tile(uv0, (2*n, 1)), np.tile(uv1, (2*n, 1))]; E.add(m, P, uv, J, W, F, both)


CFG = dict(dragon_k_hatchling=dict(mirror_lip=0, smooth_lip=30, nocuff=1, allrim=1), dragon_b_hatchling=dict(mirror_lip=0, smooth_lip=30, nocuff=1, allrim=1), dragon_c_adult=dict(poke_x=.048, poke_y=.168), dragon_f_adult_v3=dict(plain=1), dragon_h_adult_v3=dict(nocuff='tint'), dragon_g_adult=dict(curtain=1, nolip=1, tongue=(206, 96, 100), twin_shells=1, rim=(168, 44, 40), deep=(52, 10, 14), up=.02, dn=.022, lift=.03), dragon_d_hatchling=dict(mirror_lip=1, smooth_lip=14, reach=1.45), dragon_g_hatchling_v3=dict(bag=1, nocuff=1, allrim=1, retint=2, drop=(60, 100), rim=(150, 48, 44), deep=(50, 12, 16), up=.03, dn=.03), dragon_i_hatchling=dict(allrim=1, nocuff='bridge', rim=(196, 84, 88), deep=(90, 30, 40), retint=1, purple=1, near=1.4))


def fix_lips(E, m, w, s, C):
    """mirror_lip 1: take the lower-lip weights of the left side, -1: of the right side, 0: only pull outliers to their neighbours, both sides"""
    from scipy.spatial import cKDTree
    big = np.bincount(s[m['F'][:, 0]]).argmax(); nm = E.G.jnames; mp = np.array([E.ix.get(j[:-1]+{'L': 'R', 'R': 'L'}.get(j[-1], j[-1]), i) if j[-2:] in ('_L', '_R') else i for i, j in enumerate(nm)]); jc = (E.H[E.ix['lip_corner_L']]+E.H[E.ix['lip_corner_R']])/2; rad = np.linalg.norm(E.H[E.ix['lip_corner_L']]-jc)*1.6; ok = (s == big) & (np.linalg.norm((m['P']-jc)*[1, 1, .6], axis=1) < rad); a, b = np.flatnonzero(ok & (m['P'][:, 0]*C['mirror_lip'] < -.002*E.size)), np.flatnonzero(ok & (m['P'][:, 0]*C['mirror_lip'] > .002*E.size)); z = .02*E.size; j = [] if not C['mirror_lip'] else b[cKDTree(np.c_[m['P'][b]*[-1, 1, 1], m['N'][b]*[-z, z, z]]).query(np.c_[m['P'][a], m['N'][a]*z])[1]]; 
    if C['mirror_lip']: m['J'][a], m['W'][a] = mp[m['J'][j]], m['W'][j]
    else: a = np.flatnonzero(ok & (np.abs(m['P'][:, 0]) < .8*abs(E.H[E.ix['lip_corner_L']][0])))      # 0: no mirroring, only the outlier pass below on both sides
    e_ = np.unique(np.sort(np.r_[m['F'][:, :2], m['F'][:, 1:], m['F'][:, [2, 0]]], 1), axis=0); jl = np.array([q.startswith(('jaw', 'lip_lower')) for q in nm])
    for _ in range(4 if C['mirror_lip'] else 10):                                                     # a vertex alone among neighbours of the other lip follows them
        h = (m['W']*jl[m['J']]).sum(1); nb = [[] for _ in range(w.max()+1)]
        for p_, q_ in e_[np.isin(w[e_], w[a]).any(1)]: nb[w[p_]].append(q_); nb[w[q_]].append(p_)
        for i in np.unique(w[a]):
            x_ = np.array(nb[i]); 
            if len(x_): t_ = x_[np.argsort(h[x_])[len(x_)//2]]; g_ = np.flatnonzero(w == i); m_ = np.abs(h[g_]-h[t_]) > (.35 if C['mirror_lip'] else .1); m['J'][g_[m_]], m['W'][g_[m_]] = m['J'][t_].copy(), m['W'][t_].copy()
    return len(a)


def lining(E, m, w, s):
    """shells near the jaw with a long open edge loop that are neither body, eye parts nor teeth"""
    dom = E.dom(m); big = np.bincount(s[m['F'][:, 0]]).argmax(); _, rest = eye_sides(E, m, w, s, dom); r = rest[(np.linalg.norm(m['P'][rest].mean(1)-E.H[E.ix['jaw']], axis=1) < .16*E.size)]; r = r[s[r[:, 0]] != big]; return set(s[r[:, 0]].tolist())


def bag(E, m, e, c, uv):
    """mouth lining: every open lip edge is swept to the throat, palate arched up and floor down; uv(t) gives the colour"""
    nj = len(E.G.jnames); low = np.array([n.startswith(('jaw', 'lip_lower', 'tongue')) for n in E.G.jnames]); jw = (m['W']*low[m['J']]).sum(1); z = E.size; hd, jb = E.ix['head'], E.ix['jaw']; T = E.H[jb]*[0, 1, 1]+np.array(c.get('throat', (0, 0, .012)))*z; K = 7; v = np.unique(e); pos = {a: i for i, a in enumerate(v)}; n = len(v)
    D = np.zeros((n, nj)); np.add.at(D, (np.repeat(np.arange(n), 4), m['J'][v].ravel()), m['W'][v].ravel()); P, J, W, U = [], [], [], []; sg = np.where(jw[v] > .5, -c['dn'], c['up'])*z
    for k in range(K):
        t = k/(K-1); p = m['P'][v]*(1-t)+(T+np.where(jw[v] > .5, 0, c.get('lift', 0)*z)[:, None]*[0, 1, 0])*t; p[:, 1] += sg*np.sin(np.pi*min(t*1.15, 1))*np.clip(np.linalg.norm(m['P'][v]-T, axis=1)/(.09*z), 0, 1); s = t*t*(3-2*t); d = D*(1-s); d[:, hd] += s/2; d[:, jb] += s/2; o = np.argsort(-d, 1)[:, :4]; q = np.take_along_axis(d, o, 1); P.append(p); J.append(o); W.append(q/q.sum(1, keepdims=True)); U.append(np.tile(uv(t), (n, 1)))
    a, b = np.array([pos[i] for i in e[:, 0]]), np.array([pos[i] for i in e[:, 1]]); F = [f for k in range(K-1) for f in (np.c_[b+k*n, a+k*n, a+(k+1)*n], np.c_[b+k*n, a+(k+1)*n, b+(k+1)*n])]; E.add(m, np.concatenate(P), np.concatenate(U), np.concatenate(J), np.concatenate(W), np.concatenate(F)); return len(e)


def curtain(E, m, uv, c):
    """throat: a bowl behind the lip corners open to the front, upper half on the head, lower half on the jaw"""
    a, b = E.H[E.ix['lip_corner_L']], E.H[E.ix['lip_corner_R']]; hd, jb = E.ix['head'], E.ix['jaw']; z = E.size; nx, ny = 17, 15; X, V = np.meshgrid(np.linspace(-1, 1, nx), np.linspace(-1, 1, ny)); X, V = X.ravel(), V.ravel(); ry, rz, fw = c.get('bowl', (.03, .045, .03)); w = np.sqrt(np.clip(1-X**4, 0, 1)); f = V*np.pi/2
    P = (a+b)/2+X[:, None]*(a-b)/2*c.get('wide', 1.); P[:, 1] += np.sin(f)*ry*z*(.35+.65*w); P[:, 2] += (fw*(np.abs(V) > .99)-np.cos(f)*rz*w)*z
    s = np.clip(.5+V*.8, 0, 1); J = np.zeros((len(P), 4), int); W = np.zeros((len(P), 4)); J[:, 0], J[:, 1] = hd, jb; W[:, 0], W[:, 1] = s, 1-s; U = np.array([uv(.25+.7*np.cos(v)*q) for v, q in zip(f, w)]); i = (np.arange(ny-1)[:, None]*nx+np.arange(nx-1)).ravel(); E.add(m, P, U, J, W, np.r_[np.c_[i, i+1, i+nx+1], np.c_[i, i+nx+1, i+nx]])


def twins(E, V):
    """any face that some view shows from behind gets a reversed copy, so the model is closed with one-sided materials too"""
    import cells
    for n, m in E.mesh.items():
        f = np.unique(np.concatenate([V.ids(m, c)[1] for c in cells.FACE+cells.TWIN+cells.BODY])); f = f[f >= 0]; F = m['F'][f][:, ::-1]; v, i = np.unique(F, return_inverse=True); o = len(m['P'])
        for k in ('P', 'uv', 'J', 'W'): m[k] = np.r_[m[k], m[k][v]]
        m['N'] = np.r_[m['N'], -m['N'][v]]; m['F'] = np.r_[m['F'], i.reshape(-1, 3)+o]; print(n, 'twins', len(f), flush=True)


def poke(E, V):
    """big eyeballs and lids that come through the palate: drop the faces seen from the open mouth but never from outside"""
    import cells
    eye = [c for c in cells.FACE+cells.TWIN if ':eye' in c]; mouth = [c for c in cells.FACE+cells.TWIN+cells.FACE2 if c.startswith('roar') and ':jaw' in c]; names = np.array([j.startswith('eye') for j in E.G.jnames]); H = E.H
    for n, m in E.mesh.items():
        tot = 0
        for it in range(6):
            A, B = np.zeros(len(m['F']), bool), np.zeros(len(m['F']), bool)
            for c in eye: A[np.concatenate(V.ids(m, c))] = True
            for c in mouth: B[np.concatenate(V.ids(m, c))] = True
            mid = m['P'][m['F']].mean(1); k = B & (~A | (np.abs(mid[:, 0]) < CFG.get(E.name, {}).get('poke_x', 0)) & (mid[:, 1] < CFG.get(E.name, {}).get('poke_y', 0))) & names[E.dom(m)][m['F']].all(1) & (np.abs(mid[:, 0]) < max(abs(H[E.ix['eye_L']][0])*1.15, CFG.get(E.name, {}).get('poke_x', 0))) & (mid[:, 1] < H[E.ix['eye_L']][1]); tot += int(k.sum())
            if not k.any(): break
            E.drop(m, k)
        print(n, 'eye faces inside mouth dropped', tot, flush=True)


def main(name, src, dst):
    C = CFG.get(name, {})
    E = Edit(src); E.name = name; S = E.maps['basecolor'].shape[0]; m = E.mesh[E.px]; w = weld(m['P']); s = shells(w, m['F']); dom = E.dom(m); sides, _ = eye_sides(E, m, w, s, dom); big = np.bincount(s[m['F'][:, 0]]).argmax()
    y, x = E.free(72, 48); ref = []                                              # 16 px wide gradient strip: skin at the rim, dark at the ball
    for q, (c, r, e) in sides.items():
        d = np.linalg.norm(m['P']-c, axis=1); v = (s == big) & (d > 1.2*r) & (d < 1.9*r); u = np.clip((m['uv'][v]*S).astype(int), 0, S-1); ref.append(np.median(E.maps['basecolor'][u[:, 1], u[:, 0]], 0))
    ref = np.mean(ref, 0); t = np.clip((np.arange(72)-4)/64, 0, 1)[:, None]; E.maps['basecolor'][y:y+72, x:x+24] = (ref*(.72-.45*t))[:, None].round().astype(np.uint8); E.maps['orm'][y:y+72, x:x+24] = (190, 165, 0); E.maps['normal'][y:y+72, x:x+24] = (128, 128, 255); E.maps['basecolor'][y:y+72, x+24:x+48] = (np.array(C.get('rim', (150, 50, 50)))*(1-t)+np.array(C.get('deep', (50, 12, 16)))*t)[:, None].round().astype(np.uint8); E.maps['orm'][y:y+72, x+24:x+48] = (200, 110, 0); E.maps['normal'][y:y+72, x+24:x+48] = (128, 128, 255); uv0, uv1 = ([(x+12)/S, (y+4)/S], [(x+12)/S, (y+68)/S])
    for n, m in ({} if C.get('plain') else E.mesh).items():
        w = weld(m['P']); s = shells(w, m['F'])
        if 'mirror_lip' in C: print(n, 'lip weights fixed', fix_lips(E, m, w, s, C))      # lower lip was bound partly to the head
        if 'drop' in C: c_ = np.bincount(s[m['F'][:, 0]]); z = m['P'][:, 2]; sf = s[m['F'][:, 0]]; big = c_.argmax(); k = [i for i in range(len(c_)) if i != big and i in lining(E, m, w, s)]; E.drop(m, np.isin(sf, k)); w = weld(m['P']); s = shells(w, m['F'])
        if 'nocuff' in C:                                                          # ragged cut rings between skin and eyeball: the skirt alone closes the gap
            dm = E.dom(m); big = np.bincount(s[m['F'][:, 0]]).argmax(); kill = []
            for k in range(s.max()+1):
                v = np.flatnonzero(s == k)
                if k != big and (dm[v] == E.ix['head']).mean() > .5 and min(np.linalg.norm(m['P'][v]-ball(E, m, q)[0], axis=1).max()/ball(E, m, q)[1] for q in 'LR') < 1.7: kill.append(k)
            if C['nocuff'] == 'tint': m['uv'][np.isin(s, kill)] = uv0
            elif C['nocuff'] == 'bridge':
                cuffv = m['P'][np.isin(s, kill)]
                for q in 'LR':                                                     # eyeball outside the cuff ring gets the skin tint: no second iris at the eye corners
                    c, r = ball(E, m, q); d = cuffv[np.linalg.norm(cuffv-c, axis=1) < 1.7*r]-c; d /= np.linalg.norm(d, axis=1)[:, None]; ax = d.mean(0); ax /= np.linalg.norm(ax); u_ = np.cross([0, 1, 0], ax); u_ /= np.linalg.norm(u_); v_ = np.cross(ax, u_); pol = lambda a: (np.arccos(np.clip(a @ ax, -1, 1)), ((np.arctan2(a @ v_, a @ u_)+np.pi)/(2*np.pi)*36).astype(int) % 36); th, az = pol(d); inn = np.array([th[az == i].min() if (az == i).any() else np.nan for i in range(36)]); inn[np.isnan(inn)] = np.nanmedian(inn); f_ = np.flatnonzero((dm[m['F']] == E.ix['eye_'+q]).all(1)); a_ = m['P'][m['F'][f_]].mean(1)-c; a_ /= np.linalg.norm(a_, axis=1)[:, None]; th, az = pol(a_); f_ = f_[th > inn[az]-.01]; v = m['F'][f_].ravel(); o = len(m['P']); m['F'][f_] = np.arange(len(v)).reshape(-1, 3)+o
                    for k_ in ('P', 'N', 'J', 'W'): m[k_] = np.r_[m[k_], m[k_][v]]
                    m['uv'] = np.r_[m['uv'], np.tile(uv0, (len(v), 1))]; dm = E.dom(m)
                w = weld(m['P']); s = shells(w, m['F'])
            else: E.drop(m, np.isin(s[m['F'][:, 0]], kill)); w = weld(m['P']); s = shells(w, m['F'])
        dm = E.dom(m); lin = []                                                       # mouth roof stays clear of the lids: pushed out per direction to just past the lid shell
        for k in lining(E, m, w, s):
            v = np.flatnonzero(s == k)
            if min(np.linalg.norm(m['P'][v]-ball(E, m, q)[0], axis=1).max()/ball(E, m, q)[1] for q in 'LR') < 1.7: continue
            lin.append(k); mv = 0
            for q in 'LR':
                c, r = ball(E, m, q); d = m['P'][v]-c; l = np.linalg.norm(d, axis=1); L_ = m['P'][np.isin(dm, [E.ix['eyelid_upper_'+q], E.ix['eyelid_lower_'+q], E.ix['eye_'+q]])]-c; ll = np.linalg.norm(L_, axis=1); cs = (d/l[:, None]) @ (L_/ll[:, None]).T; ex = np.where(cs > .92, ll, 0).max(1)*1.06; g = np.maximum(l, ex); mv = max(mv, (g-l).max()); m['P'][v] = c+d*(g/l)[:, None]
        if lin and not C.get('bag'):                                               # lining triangles whose atlas area was overwritten with skin: sample the clean gradient strip instead
            fi = np.flatnonzero(np.isin(s[m['F'][:, 0]], lin)); g = np.random.default_rng(0).dirichlet((1, 1, 1), 40); px = np.clip((np.einsum('kj,njd->nkd', g, m['uv'][m['F'][fi]])*S).astype(int), 0, S-1); cl = E.maps['basecolor'][px[..., 1], px[..., 0]].astype(float); red = cl[..., 0] > 1.35*np.maximum(cl[..., 1], cl[..., 2]*.93); bad = (~red).mean(1) > .02
            if bad.any() and (~bad).sum() > 20:
                good = np.unique(m['F'][fi[~bad]]); gc = np.median(cl[~bad], 1); lu = gc.mean(1); lo, hi = np.percentile(lu, [5, 95]); vl = np.zeros(len(m['P'])); vc = np.zeros(len(m['P']))
                for k in range(3): np.add.at(vl, m['F'][fi[~bad], k], lu); np.add.at(vc, m['F'][fi[~bad], k], 1)
                vl /= np.maximum(vc, 1); C.setdefault('strip', (np.array(C['rim'], float), np.array(C['deep'], float)) if 'rim' in C else (gc[lu >= hi].mean(0), gc[lu <= lo].mean(0))); hi_, lo_ = (x_.mean() for x_ in C['strip']); v = m['F'][fi[bad]].ravel(); nn = good[((m['P'][v][:, None]-m['P'][good][None])**2).sum(2).argmin(1)]; tt = np.clip((hi_-vl[nn])/(hi_-lo_+1e-6), 0, 1); o = len(m['P']); m['F'][fi[bad]] = np.arange(len(v)).reshape(-1, 3)+o
                for k in ('P', 'N', 'J', 'W'): m[k] = np.r_[m[k], m[k][v]]
                m['uv'] = np.r_[m['uv'], np.c_[np.full(len(v), (x+36)/S), (y+4+64*tt)/S]]; w = weld(m['P']); s = shells(w, m['F']); t_ = np.clip((np.arange(72)-4)/64, 0, 1)[:, None]; E.maps['basecolor'][y:y+72, x+24:x+48] = (C['strip'][0]*(1-t_)+C['strip'][1]*t_)[:, None].round().astype(np.uint8)
            print(n, 'lining triangles re-coloured', int(bad.sum()), 'of', len(fi))
        if 'smooth_lip' in C:                                                      # ragged cut along the lower lip
            _, rs = eye_sides(E, m, w, s, E.dom(m)); big = np.bincount(s[m['F'][:, 0]]).argmax(); rs = rs[(s[rs[:, 0]] == big) & (np.linalg.norm(m['P'][rs].mean(1)-E.H[E.ix['jaw']], axis=1) < .16*E.size)]; nw = w.max()+1; X = np.zeros((nw, 3)); X[w] = m['P']; ea, eb = w[rs[:, 0]], w[rs[:, 1]]; dg = np.bincount(np.r_[ea, eb], minlength=nw); u = np.flatnonzero(dg)
            for _ in range(C['smooth_lip']): Y = np.zeros((nw, 3)); np.add.at(Y, ea, X[eb]); np.add.at(Y, eb, X[ea]); X[u] = .5*X[u]+.5*Y[u]/dg[u, None]
            v = np.flatnonzero(dg[w] > 0); m['P'][v] = X[w[v]]
        if 'retint' in C:                                                          # skin triangles at the eye corner that sample old eye pixels: flat skin tint
            lum = E.maps['basecolor'][..., :3].mean(2); dm = E.dom(m); no = np.isin(dm, [i for i, q in enumerate(E.G.jnames) if q.startswith(('eye_', 'eyelid'))]); mid = m['P'][m['F']].mean(1); near = np.min([np.linalg.norm(mid-ball(E, m, q)[0], axis=1)/ball(E, m, q)[1] for q in 'LR'], 0) < C.get('near', 1.9); g = np.random.default_rng(0).dirichlet((1, 1, 1), 40); f = np.flatnonzero(near & ~no[m['F']].any(1) & ~np.isin(s[m['F'][:, 0]], lin)); px = np.clip((np.einsum('kj,njd->nkd', g, m['uv'][m['F'][f]])*S).astype(int), 0, S-1); l = lum[px[..., 1], px[..., 0]]; f = f[((l < 40).mean(1) > .08) & ((l > 170).mean(1) > .08) | ((l < 40).mean(1) > .5) | ('purple' in C)*((lambda q: ((q[..., 2] > 1.05*q[..., 1]) | (q.min(-1) > 215)).mean(1) > .06)(E.maps['basecolor'][px[..., 1], px[..., 0]].astype(float))) | (C['retint'] > 1)*((lambda q: (q[..., 1] > .72*q[..., 0]).mean(1) > .25)(E.maps['basecolor'][px[..., 1], px[..., 0]].astype(float)))]; o = len(m['P']); v = m['F'][f].ravel(); m['F'][f] = np.arange(len(v)).reshape(-1, 3)+o
            for k in ('P', 'N', 'J', 'W'): m[k] = np.r_[m[k], m[k][v]]
            m['uv'] = np.r_[m['uv'], np.tile(uv0, (len(v), 1))]; print(n, 'retinted', len(f)); w = weld(m['P']); s = shells(w, m['F'])
        if 'purple' in C:                                                          # flat-coloured closing faces of the mouth corner: lip colour
            q_ = np.array([j.startswith(('jaw', 'lip')) for j in E.G.jnames])[E.dom(m)][m['F']].all(1) & (np.ptp(m['uv'][m['F']], axis=1).max(1) < 1e-6); v = m['F'][q_].ravel(); o = len(m['P']); m['F'][q_] = np.arange(len(v)).reshape(-1, 3)+o
            for k in ('P', 'N', 'J', 'W'): m[k] = np.r_[m[k], m[k][v]]
            m['uv'] = np.r_[m['uv'], np.tile([(x+36)/S, (y+24)/S], (len(v), 1))]; w = weld(m['P']); s = shells(w, m['F'])
        dom = E.dom(m); sides, rest = eye_sides(E, m, w, s, dom); big = np.bincount(s[m['F'][:, 0]]).argmax(); info = []; F0 = m['F']
        head = E.ix['head']; todo = []
        for q, (c, r, e) in sides.items():
            d = m['P'][e]-c; l = np.linalg.norm(d, axis=2); k = (l > .97*r).any(1) & (l < C.get('reach', 9)*r).all(1); e, d, l = e[k], d[k], l[k]; T = c+d/l[..., None]*np.minimum(l, .975*r)[..., None]; nq = np.cross(m['P'][e[:, 0]]-m['P'][e[:, 1]], T[:, 0]-m['P'][e[:, 1]]); fw = d.mean((0, 1)); fw /= np.linalg.norm(fw); k = ((nq @ fw) > 0) | ('allrim' in C); e, T = e[k], T[k]
            if C.get('nocuff') == 'bridge': cv = cuffv[np.linalg.norm(cuffv-c, axis=1) < 1.7*r]; T = cv[((m['P'][e][:, :, None]-cv)**2).sum(-1).argmin(-1)]
            J = np.zeros((len(e), 2, 4), int); J[..., 0] = head; W = np.zeros((len(e), 2, 4)); W[..., 0] = 1; info.append(f'{q} {len(e)}'); todo.append((e, T, J, W, uv0, uv1))
        # mouth: open skin rim -> nearest open rim of the lining shells
        jaw = E.H[E.ix['jaw']]; near = np.linalg.norm(m['P'][rest].mean(1)-jaw, axis=1) < .16*E.size; r_ = rest[near]; mw = (m['W']*np.array([q.startswith(('jaw', 'lip')) for q in E.G.jnames])[m['J']]).sum(1); ne = np.min([np.linalg.norm(m['P'][r_].mean(1)-c, axis=1)/r for c, r, _ in sides.values()], 0); r_ = r_[(ne > 1.75) | (mw[r_] > .3).all(1)]; lip = r_[s[r_[:, 0]] == big]; L = [z for z in loops(w, r_[s[r_[:, 0]] != big]) if len(z) > 6]
        if 'tongue' in C:                                                          # tongue shell gets its own pink patch
            tb = np.array([q.startswith('tongue') for q in E.G.jnames])[dom]; b0 = E.maps['basecolor']; f_ = tb[m['F']].all(1); v_ = np.unique(m['F'][f_])
            for t_ in m['uv'][m['F'][f_]]: cv2.fillConvexPoly(b0, (t_*S).round().astype(np.int32), C['tongue'], 8)
            info.append(f'tongue {f_.sum()}')
        if C.get('bag'): info.append(f'bag {bag(E, m, lip, C, lambda t: [(x+36)/S, (y+4+64*t)/S])}')
        if C.get('curtain'): curtain(E, m, lambda t: [(x+36)/S, (y+4+64*t)/S], C)
        if C.get('twin_shells'):
            k = np.isin(s[m['F'][:len(F0), 0]] if len(m['F']) >= len(F0) and len(s) >= m['F'][:len(F0)].max()+1 else [], list(set(s[r_[:, 0]].tolist())-{big})); F = m['F'][:len(F0)][k][:, ::-1]; v, i = np.unique(F, return_inverse=True); o = len(m['P']); [m.__setitem__(q, np.r_[m[q], m[q][v]]) for q in ('P', 'uv', 'J', 'W')]; m['N'] = np.r_[m['N'], -m['N'][v]]; m['F'] = np.r_[m['F'], i.reshape(-1, 3)+o]; info.append(f'shell twins {k.sum()}')
        if C.get('bag') or C.get('nolip'): pass
        elif len(lip) and not L:
            for z in loops(w, lip):                                       # small hole in a closed sculpt: fan to its centre
                c0 = m['P'][z[:, 0]].mean(0); info.append(f'hole {len(z)}'); k = len(z); jj = m['J'][z[0, 0]]; E.add(m, np.r_[m['P'][z[:, 0]], m['P'][z[:, 1]], np.tile(c0, (k, 1))], (np.tile([(x+36)/S, (y+24)/S], (3*k, 1)) if 'rim' in C else np.r_[m['uv'][z[:, 0]], m['uv'][z[:, 1]], m['uv'][z[:, 0]]]), np.r_[m['J'][z[:, 0]], m['J'][z[:, 1]], np.tile(jj, (k, 1))], np.r_[m['W'][z[:, 0]], m['W'][z[:, 1]], np.tile(m['W'][z[0, 0]], (k, 1))], np.c_[np.arange(k)+k, np.arange(k), np.arange(k)+2*k])
        elif len(lip) and L:
            from scipy.spatial import cKDTree
            t = np.unique(np.concatenate(L)); jw = (m['W']*(np.char.startswith(np.array(E.G.jnames), 'jaw') | np.char.startswith(np.array(E.G.jnames), 'lip_lower') | np.char.startswith(np.array(E.G.jnames), 'tongue'))[m['J']]).sum(1)[:, None]*.15*E.size; X = np.c_[m['P'], jw]; dd, j = cKDTree(X[t]).query(X[lip]); k = dd.max(1) < .04*E.size; lip, j = lip[k], t[j[k]]; info.append(f'lip {len(lip)} of {len(k)} max gap {dd[k].max()/E.size*100 if k.any() else 0:.2f}%'); n_ = len(lip)
            todo.append((lip, m['P'][j], m['J'][j], m['W'][j], None, np.tile([(x+36)/S, (y+4+64*.12)/S], j.shape+(1,))))
        for e, T, J, W, a, b in todo:
            if a is not None: skirt(E, m, e, T, J, W, a, b)
            elif len(e):
                k = len(e); i = np.arange(k); F = np.r_[np.c_[i+k, i, i+3*k], np.c_[i+k, i+3*k, i+2*k]]; E.add(m, np.concatenate([m['P'][e[:, 0]], m['P'][e[:, 1]], T[:, 1], T[:, 0]]), np.concatenate([b[:, 0], b[:, 1], b[:, 1], b[:, 0]]), np.concatenate([m['J'][e[:, 0]], m['J'][e[:, 1]], J[:, 1], J[:, 0]]), np.concatenate([m['W'][e[:, 0]], m['W'][e[:, 1]], W[:, 1], W[:, 0]]), F)
        print(n, len(F0), '->', len(m['F']), info, 'unhandled open edges near mouth', int(near.sum()) if not L else 0, flush=True)
    from soft import View; V = View(src); poke(E, V); twins(E, V); E.save(dst)


if __name__ == '__main__': main(*sys.argv[1:4])
