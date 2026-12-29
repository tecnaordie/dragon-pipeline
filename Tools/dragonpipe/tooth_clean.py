"""Teeth of a sculpted adult mouth: find them by thickness (rays into the body), part a tooth strand that joins both jaws into two closed points,
paint every tooth ivory, the rest of the mouth gum/tongue (mouthpaint.paint), and give white smears on the lip clean skin texels.
Only the Proxy is edited: run lod_rebuild.py afterwards.   usage: py tooth_clean.py <in.glb> <out.glb> [thick=.008] [lips=1] [soft=5] [edge=1] [red=0] [back=-9]
  soft = how far the gum colour fades onto the lip, edge = longest triangle side of a tooth (fraction of size), red = share of red samples a gum triangle needs, back = no teeth behind this z from the jaw bone; lips=0 leaves the skin alone (the smear rule knows only dark blue skin)"""
import os, sys, numpy as np
os.environ.setdefault('DRAGONPIPE_SPECIES', 'dragon_j_adult')
from gfix import *
from soft import View, unit
from lid_rebuild import ray_r
from mouthpaint import paint, D, CFG
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def texcol(E, m, F, k=.6):
    T = E.maps['basecolor']; S = len(T); u = m['uv'][F]; c = u.mean(1, keepdims=True); p = np.concatenate([c, u*k+c*(1-k)], 1); return T[(p[..., 1]*S).astype(int) % S, (p[..., 0]*S).astype(int) % S].astype(float)


def find(E, thick, red_=0.):
    m = E.mesh[E.px]; P, F = m['P'], m['F']; z = E.size; w = weld(P); sh = shells(w, F)[F[:, 0]]; big = np.bincount(sh).argmax(); C = P[F].mean(1); near = (np.linalg.norm(C-E.H[E.ix['jaw']]-np.array([0, 0, .05*z]), axis=1) < .085*z) & (sh == big)
    c = texcol(E, m, F); red = ((c[..., 0] > 1.35*c[..., 1]) & (c[..., 0] > 1.35*c[..., 2]) & (c[..., 0] > 50) & (c[..., 1] < 1.3*c[..., 2])).mean(1) > red_; inn = near & red; n = np.cross(P[F[:, 1]]-P[F[:, 0]], P[F[:, 2]]-P[F[:, 0]]); n /= np.linalg.norm(n, axis=1)[:, None]+1e-12
    X = P[F[near]].reshape(-1, 3); G = np.arange(len(X)).reshape(-1, 3); th = np.full(len(F), np.inf); R = np.random.default_rng(0)
    for i in np.flatnonzero(near): th[i] = np.median(ray_r(np.array([-n[i]]+[unit(-n[i]+.45*unit(R.normal(size=3))) for _ in range(6)]), X-(C[i]-n[i]*2e-5*z), G))/z
    t = near & (th < thick); wf = w[F]; f = np.flatnonzero(t); N = w.max()+1; g = connected_components(coo_matrix((np.ones(2*len(f)), (np.r_[wf[f, 0], wf[f, 1]], np.r_[wf[f, 1], wf[f, 2]])), (N, N)), False)[1][wf[f, 0]]; ok = np.isin(g, g[np.isin(wf[f], wf[inn & ~t]).any(1)]); t = np.zeros(len(F), bool); t[f[ok]] = True; return w, near, inn | t, t, dict(zip(f[ok], g[ok]))


def part(E, w, t, comp):
    """a tooth component with one end on each jaw: every triangle across the middle becomes two, each closed to its own point; both halves rigid"""
    m = E.mesh[E.px]; F = m['F']; low = np.array([n.startswith(('jaw', 'lip_lower', 'tongue')) for n in E.G.jnames]); jw = (m['W']*low[m['J']]).sum(1); cut = 0
    for g in set(comp.values()):
        f = np.array([i for i, q in comp.items() if q == g]); v = np.unique(F[f]); lo_, hi_ = jw[v].min(), jw[v].max(); c_ = (lo_+hi_)/2; hi = jw[v] > c_; root = np.isin(w[v], w[F[~t]])
        if hi_-lo_ < .25 or lo_ > .35 or hi_ < .45 or not (root & hi).any() or not (root & ~hi).any(): continue
        P = m['P']; a, b = P[v[root & ~hi]].mean(0), P[v[root & hi]].mean(0); mid = (a+b)/2; print('strand at', ((mid-E.H[E.ix['jaw']])/E.size).round(3), 'tris', len(f), 'length', (np.linalg.norm(a-b)/E.size).round(4)); cut += 1; tip = {}; side = jw > c_
        for s in (False, True):
            src = v[root & (hi == s)]; k = src[np.argmax(jw[src] if s else -jw[src])]; q = v[~root & (hi == s)]; m['J'][q] = m['J'][k]; m['W'][q] = m['W'][k]; e = a if not s else b; tip[s] = len(m['P'])
            for key, val in dict(P=e+(mid-e)*.8, N=unit(mid-e), uv=m['uv'][k], J=m['J'][k], W=m['W'][k]).items(): m[key] = np.r_[m[key], np.asarray(val)[None].astype(m[key].dtype)]
        x = f[(side[F[f]].any(1)) & (~side[F[f]].all(1))]; new = []
        for i in x:
            for s in (False, True):
                r = [int(q) if side[q] == s else tip[s] for q in F[i]]
                if len(set(r)) == 3: new.append(r)
        keep = np.ones(len(m['F']), bool); keep[x] = False; t = np.r_[t[keep], np.ones(len(new), bool)]; idx = np.cumsum(keep)-1; comp = {int(idx[i]): q for i, q in comp.items() if keep[i]}; m['F'] = F = np.r_[F[keep], np.array(new, F.dtype)]; w = weld(m['P']); jw = np.r_[jw, 0, 1]
    print('strands parted', cut); return t


def main(name, src, dst, thick=.008, lips=1., soft=5, edge=1., red=0., back=-9.):
    E = Edit(src); V = View(src); w, near, inn, t, comp = find(E, thick, red); print('tooth tris', int(t.sum()), 'mouth tris', int(inn.sum())); n0 = len(E.mesh[E.px]['F']); t = part(E, w, t, comp)
    m = E.mesh[E.px]; F = m['F']; w, near, inn, t2, _ = find(E, thick, red); t = t | t2; inn |= t; P = m['P']; L = np.linalg.norm(P[F]-P[F[:, [1, 2, 0]]], axis=2).max(1)/E.size; print('longest tooth edges', np.sort(L[t])[::-1][:12].round(4)); zz = (P[F].mean(1)[:, 2]-E.H[E.ix['jaw'], 2])/E.size; print('tooth z', np.histogram(zz[t], 12)); t &= (L < edge) & (zz > back); T = E.maps['basecolor']; w = weld(P); N = w.max()+1
    c = texcol(E, m, F, .8); white = (c.min(2) > 125).any(1) & near & ~t & np.isin(w[F], w[F[inn]]).any(1); iv = np.zeros(N); cnt = np.zeros(N); tv = np.zeros(N); tc = np.zeros(N)
    for k in range(3): np.add.at(iv, w[F[:, k]], inn*1.); np.add.at(cnt, w[F[:, k]], 1.); np.add.at(tv, w[F[:, k]], t*1.)
    iv = (iv/np.maximum(cnt, 1))[w]; tv = (tv/np.maximum(cnt, 1))[w]; tv = np.clip(tv*1.25, 0, 1)
    ed = np.r_[F[:, :2], F[:, 1:], F[:, [2, 0]]]; A = coo_matrix((np.ones(2*len(ed)), (np.r_[w[ed[:, 0]], w[ed[:, 1]]], np.r_[w[ed[:, 1]], w[ed[:, 0]]])), (N, N)).tocsr(); dg = np.asarray(A.sum(1)).ravel()+1e-9; y = np.zeros(N); y[w] = iv
    for _ in range(int(soft)): y = .5*y+.5*(A @ y)/dg
    iv = np.where(iv > .99, np.maximum(y[w], .8), y[w]); full = np.isin(w, w[F[t]]) & (tv > .6); iv[full] = 1
    if lips: smear(E, m, near & ~inn, inn)
    paint(E, V, {**D, **CFG.get(name, {})}, iv, tv); specks(E, m, inn & ~np.isin(w[F], w[F[t]]).any(1)); remap(E, m, inn, t); E.save(dst)


def remap(E, m, inn, t):
    """needle triangles without paintable texels show black or white dots: they take the uv of the nearest clean triangle of their kind"""
    F = m['F']; c = texcol(E, m, F, .97); C = m['P'][F].mean(1); U = m['uv'][F]; S = len(E.maps['basecolor']); area = np.abs((U[:, 1, 0]-U[:, 0, 0])*(U[:, 2, 1]-U[:, 0, 1])-(U[:, 1, 1]-U[:, 0, 1])*(U[:, 2, 0]-U[:, 0, 0]))*S*S; tot = 0; w = weld(m['P']); sh = shells(w, F)[F[:, 0]]; out = np.isin(w[F], w[F[~inn & (sh == np.bincount(sh).argmax())]]).any(1); edge = np.isin(w[F], w[F[out & ~t]]).any(1) | out
    red = inn & ~t
    for sel, bad in ((t, (c.min(2) < 95).any(1)), (inn & ~t & ((area < 12) & ~edge), (c.min(2) > 118).any(1) | (c[..., 2] > c[..., 0]).any(1))):
        b = np.flatnonzero(sel & bad); g = np.flatnonzero((t if sel is t else red) & ~bad & (area > 12))
        for i in b:
            q = g[np.linalg.norm(C[g]-C[i], axis=1).argmin()]; u = m['uv'][F[q]]; u = u.mean(0)+.5*(u-u.mean(0)); o = len(m['P'])
            for k in ('P', 'N', 'J', 'W'): m[k] = np.r_[m[k], m[k][m['F'][i]]]
            m['uv'] = np.r_[m['uv'], u]; m['F'][i] = [o, o+1, o+2]; tot += 1
    print('needle triangles remapped', tot); E.drop(m, np.zeros(len(m['F']), bool))


def specks(E, m, sel):
    """pale texels at the island borders of gum and palate triangles take the nearest gum texel"""
    T = E.maps['basecolor']; S = len(T); im = Image.new('L', (S, S)); d = ImageDraw.Draw(im)
    for q in m['F'][sel]: d.polygon([tuple(x) for x in m['uv'][q]*S], fill=1, outline=1)
    M = np.asarray(im) > 0; bad = M & (T[..., 1] > 118); i = ndi.distance_transform_edt(~(M & ~bad), return_distances=False, return_indices=True); T[bad] = T[i[0][bad], i[1][bad]]; print('pale gum texels', int(bad.sum()))


def smear(E, m, skin_, inn):
    T = E.maps['basecolor']; S = len(T); F = m['F']; im = Image.new('L', (S, S)); d = ImageDraw.Draw(im); w = weld(m['P']); ring = np.isin(w, w[F[inn]])
    for _ in range(3): ring = np.isin(w, w[F[ring[F].any(1)]])
    for q in F[skin_ & ring[F].any(1)]: d.polygon([tuple(x) for x in m['uv'][q]*S], fill=1, outline=1)
    M = np.asarray(im) > 0; c = T.astype(int); mn = c.min(2); warm = c[..., 0] > c[..., 2]; bad = M & ((mn > 150) | (warm & (mn > 60)) | (warm & (c[..., 0] > 110))); bad = ndi.binary_dilation(bad, iterations=1) & M; good = np.argwhere(M & ~bad); R = np.random.default_rng(1); p = good[R.integers(len(good), size=int(bad.sum()))]; T[bad] = T[p[:, 0], p[:, 1]]; print('lip smear texels', int(bad.sum()), 'of', int(M.sum()))


if __name__ == '__main__': o = dict(a.split('=') for a in sys.argv[3:]); main(pathlib.Path(sys.argv[1]).name.replace('_game.glb', ''), sys.argv[1], sys.argv[2], float(o.get('thick', .008)), float(o.get('lips', 1)), float(o.get('soft', 5)), float(o.get('edge', 1)), float(o.get('red', 0)), float(o.get('back', -9)))
