"""Find the raised struts of a resting LEFT wing on both faces: cheapest path along the ridges of a relief map from the wrist to each finger tip. Look at the picture, correct with way points, run again.
usage: py strut_trace.py <game.glb> <out.json> <preview.jpg> [way.json]
way.json {"back": {"S3": [[x,y],..], "S5": [..]}, "front": {..}, "loose": {"2": "S5"}}: pixels of the preview's left column (1100x900 per picture; row 1 back = outside, row 2 front = inside).
S1..Sk get wrist and tip by themselves unless the list starts with "!" (points are the full way); "=" = straight through the points, no search; null = strut absent on this face."""
import sys, json, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from strut_overlay import *
from scipy.ndimage import gaussian_filter, gaussian_filter1d, median_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
WH = (1100, 900); COL = [(255, 60, 60), (255, 170, 0), (60, 230, 60), (255, 40, 220), (0, 220, 255), (150, 60, 255), (240, 240, 0)]


def maps(V, q='L'):
    """depth of both faces over the wing plane; same frame for both, seen from outside"""
    c, z, w = plane(V, q); r = unit(np.cross((0, 1, 0), z)); u = np.cross(z, r); X = V.m['P'][w]; a, b = X @ r, X @ u; W = max(np.ptp(a), np.ptp(b)*WH[0]/WH[1])*1.06; t = r*(a.max()+a.min())/2+u*(b.max()+b.min())/2+z*(c @ z); k = WH[0]/W
    F = V.m['F'][w[V.m['F']].any(1)]; R = V.m['P']-t; S = np.stack([R @ r*k+WH[0]/2, WH[1]/2-R @ u*k, -(R @ z)], 1); Z1, I1, _, _ = raster(S, F, WH[1], WH[0], False); S[:, 2] *= -1; Z2, _, _, _ = raster(S, F, WH[1], WH[0], False)
    return -Z1, Z2, I1 >= 0, (t, r, u, z, k, W)


class Trace:
    def __init__(s, path):
        s.V = View(path); A, B, s.h, s.fr = maps(s.V); s.D = dict(front=A, back=B); size = s.V.size; h = s.h.astype(float); s.k = s.fr[4]
        s.D = {f: np.where(s.h, D, 0) for f, D in s.D.items()}; g = 14; s.rel = {}
        for f, D in s.D.items(): d = np.where(s.h, D-gaussian_filter(D, g)/np.maximum(gaussian_filter(h, g), 1e-3), 0); s.rel[f] = d*(1 if f == 'front' else -1)
        # the wing plane normal points to the outside for +z = towards +x,+y: "front" map is the face at +normal
        P = s.V.P; m = s.V.m; dom = m['J'][np.arange(len(m['P'])), m['W'].argmax(1)]; s.K = max(int(n.split('_')[2]) for n in P.n if n.startswith('wing_finger_')); s.wrist = s.px(P.H[P.ix['wing_hand_L']]); s.tip = {}
        for n, a, e in bones(s.V):
            if n.startswith('wing_finger') and n.endswith('_03_L'): s.tip[int(n[12])] = s.px(e)

    def px(s, x): t, r, u, z, k, _ = s.fr; return np.array([(x-t) @ r*k+WH[0]/2, WH[1]/2-(x-t) @ u*k])

    def inside(s, p):
        y, x = np.nonzero(s.h); i = np.argmin((x-p[0])**2+(y-p[1])**2); return int(x[i]), int(y[i])

    def path(s, face, pts, trim=True):
        A = gaussian_filter(s.rel[face], 2.5)[::2, ::2]; ok = s.h[::2, ::2]; hi = np.percentile(A[ok], 97); H, W = A.shape; c = np.where(ok, 1/(.05+np.clip(A/hi, 0, 1.5))**2.5, 1e4); I = np.arange(H*W).reshape(H, W); e = []
        for dy, dx, l in ((0, 1, 1), (1, 0, 1), (1, 1, 1.414), (1, -1, 1.414)): a = I[:H-dy, max(0, -dx):W-max(0, dx)].ravel(); b = I[dy:, max(0, dx):W-max(0, -dx)].ravel(); e.append((a, b, l*(c.ravel()[a]+c.ravel()[b])/2))
        i, j, w = [np.concatenate(x) for x in zip(*e)]; G = coo_matrix((w, (i, j)), (H*W, H*W)).tocsr(); out = []; pts = [tuple(v//2 for v in s.inside(p)) for p in pts]
        for p, q in zip(pts[:-1], pts[1:]):
            a, g = int(I[p[1], p[0]]), int(I[q[1], q[0]]); pr = dijkstra(G, False, a, return_predecessors=True)[1]; l = [g]
            while l[-1] != a: l.append(pr[l[-1]])
            out += l[::-1][1 if out else 0:]
        P2 = 2.*np.array([(k % W, k//W) for k in out]); S = gaussian_filter1d(P2, 6, axis=0, mode='nearest'); S[0], S[-1] = P2[0], P2[-1]; far = np.linalg.norm(S-s.wrist, axis=1) < 45; return S[np.flatnonzero(far)[-1]:] if trim and far.any() else S      # no hook around the wrist

    def centre(s, face, S):
        """middle of the raised band under every point of the path, and the typical half width of the band (pixels)"""
        A = gaussian_filter(s.rel[face], 1.5); g = np.arange(-45, 46); T = np.gradient(gaussian_filter1d(S, 8, axis=0, mode='nearest'), axis=0); T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9); N = np.stack([-T[:, 1], T[:, 0]], 1); off, half = np.zeros(len(S)), np.zeros(len(S))
        for i, (p, n) in enumerate(zip(S, N)):
            q = (p+g[:, None]*n).round().astype(int); ok = (q >= 0).all(1) & (q[:, 0] < WH[0]) & (q[:, 1] < WH[1]); v = np.where(ok, A[q[:, 1].clip(0, WH[1]-1), q[:, 0].clip(0, WH[0]-1)], -1); c = 45+np.argmax(v[37:54])-8; t = .3*v[c]
            if v[c] <= 0: continue
            a = b = c
            while a > 0 and v[a-1] > t: a -= 1
            while b < 90 and v[b+1] > t: b += 1
            if b-a < 70: off[i], half[i] = g[(a+b)//2], (b-a)/2
        ok = half > 0; half[~ok] = np.median(half[ok]) if ok.any() else 8; o = gaussian_filter1d(median_filter(off, 31, mode='nearest'), 12, mode='nearest'); o *= np.clip(np.minimum(np.arange(len(S)), np.arange(len(S))[::-1]*1.5)/25, 0, 1); return S+o[:, None]*N, float(np.median(half))

    def world(s, face, S):
        t, r, u, z, k, _ = s.fr; p = np.array([s.inside(q) for q in S]); d = s.D[face][p[:, 1], p[:, 0]]; return t+np.outer((S[:, 0]-WH[0]/2)/k, r)+np.outer((WH[1]/2-S[:, 1])/k, u)+np.outer(d, z)


def trace(path, out, prev, way=None):
    T = Trace(path); w = json.load(open(way)) if way else {}; res = dict(back={}, front={}, loose=w.get('loose', {}), half={}); px = {}
    for f in res:
        if f in ('loose', 'half'): continue
        y = w.get(f, {})
        for n in dict.fromkeys([*(f'S{i}' for i in range(1, T.K+1)), *y]):
            p = y.get(n, [])
            if p is None: continue                                             # null = this strut does not exist on this face
            flag = p[0] if p and isinstance(p[0], str) else ''; p = p[1:] if flag else p
            if n[1:].isdigit() and int(n[1:]) <= T.K and not flag: p = [T.wrist+(T.tip[int(n[1:])]-T.wrist)*.02, *p, T.tip[int(n[1:])]]
            if flag == '=': S = np.array(p, float); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(S, axis=0), axis=1))]; g = np.linspace(0, l[-1], 160); S = np.stack([np.interp(g, l, S[:, i]) for i in (0, 1)], 1)      # "=" straight through the points
            else: S = T.path(f, p, not flag)
            S, hw = T.centre(f, S); res['half'][f+':'+n] = hw/T.k
            px[f, n] = S; L = T.world(f, S); res[f][n] = L[np.unique(np.linspace(0, len(L)-1, 60).astype(int))].round(5).tolist()
    if 'wrist' in w: p = np.array([w['wrist']], float); res['wrist'] = ((T.world('back', p)+T.world('front', p))/2)[0].tolist()
    pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True); json.dump(res, open(out, 'w')); ims = []; t, r, u, z, k, W = T.fr; wm = plane(T.V)[2]; F = T.V.m['F'][wm[T.V.m['F']].any(1)]; pt = T.V.paint
    for f in ('back', 'front'):
        if pt is not None: T.V.paint = pt[wm[T.V.m['F']].any(1)]
        im = T.V.shot(T.V.P.rest, t, z if f == 'front' else -z, W, WH, F=F, mark=False)[0].convert('RGB'); T.V.paint = pt; im = im.transpose(Image.FLIP_LEFT_RIGHT) if f == 'back' else im
        A = gaussian_filter(T.rel[f], 1.5); R = Image.fromarray((np.clip(.35+A/np.percentile(A[T.h], 97)*.5, 0, 1)*255*np.where(T.h, 1, .3)).astype(np.uint8)).convert('RGB'); paint = im.copy()
        for J in (paint, ImageDraw.Draw(R) and R):
            D = ImageDraw.Draw(J)
            for (g, n), S in px.items():
                if g != f: continue
                co = COL[(int(n[1])-1) % 7]; D.line([tuple(p) for p in S[::3]], fill=co, width=5 if J is paint else 2); e = S[int(len(S)*.6)]; D.text(tuple(e), n, fill=(255, 255, 255), font_size=30, stroke_width=3, stroke_fill=(0, 0, 0))
            for i in range(100, 1100, 100): D.text((i, 2), str(i), fill=(255, 255, 0) if J is R else (90, 0, 0), font_size=13); D.line([(i, 0), (i, 900)], fill=(110, 110, 110))
            for i in range(100, 900, 100): D.text((2, i), str(i), fill=(255, 255, 0) if J is R else (90, 0, 0), font_size=13); D.line([(0, i), (1100, i)], fill=(110, 110, 110))
        D = ImageDraw.Draw(paint); D.text((300, 860), f'{pathlib.Path(path).stem} {f}', fill=(200, 0, 0), font_size=24); ims += [paint, R]
    sheet(ims, 2, prev)


if __name__ == '__main__': trace(*sys.argv[1:5])
