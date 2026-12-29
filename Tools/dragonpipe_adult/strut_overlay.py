"""Do the wing bones lie on the visible struts? Draws the wing bones of a finished GLB over the resting wing, seen square to the wing plane.
usage: py strut_overlay.py <out.jpg> <game.glb>[,<game.glb>...] [--bones 0] [--side L] [--grey 1]        one row per model: from above / outside, from below / inside
red = fingers, orange = arm, blue = membrane helpers, big dot = joint. Every red chain has to run on a raised strut from the wrist to its tip."""
import sys, pathlib
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent.parent/'dragonpipe')]
from soft import *


def plane(V, q='L'):
    """(centre, screen right, screen up, normal) of the resting wing, up = towards the wrist side"""
    n = np.array(V.P.n); m = V.m; dom = n[m['J'][np.arange(len(m['P'])), m['W'].argmax(1)]]; w = np.array([x.startswith(('wing_finger', 'wing_membrane', 'wing_hand', 'wing_forearm')) and x[-1] == q for x in dom]); X = m['P'][w]; c = X.mean(0)
    vt = np.linalg.svd(X-c, full_matrices=False)[2]; z = vt[2]*np.sign(vt[2] @ (1 if q == 'L' else -1, .6, 0)); return c, z, w


def bones(V):
    """[(name, head, tail)]; the last joint of a finger ends at its farthest vertex along the bone"""
    P, m = V.P, V.m; dom = m['J'][np.arange(len(m['P'])), m['W'].argmax(1)]; out = []; T = V.G.g['asset'].get('extras', {}).get('strut_tips', {})
    for i, n in enumerate(P.n):
        if not n.startswith('wing_') or 'corrective' in n: continue
        kids = [k for k in range(len(P.n)) if P.par[k] == i and P.n[k].startswith('wing_')]; nx = n[:-4]+f'{int(n[-4:-2])+1:02d}'+n[-2:] if n[-4:-2].isdigit() else None
        if nx in P.ix: t = P.H[P.ix[nx]]
        elif n.startswith('wing_finger') and n[12]+n[-1] in T: t = np.array(T[n[12]+n[-1]])
        elif n.startswith('wing_finger'):
            X = m['P'][dom == i]; d = unit(P.H[i]-P.H[P.par[i]]); t = X[((X-P.H[i]) @ d-.6*np.linalg.norm(np.cross(X-P.H[i], d), axis=1)).argmax()] if len(X) else P.H[i]
        elif n.startswith('wing_membrane'): t = P.H[i]
        else: t = P.H[next((k for k in kids if P.n[k].startswith({'wing_scapula': 'wing_root', 'wing_root': 'wing_upper', 'wing_upperarm': 'wing_fore', 'wing_forearm': 'wing_hand', 'wing_hand': 'wing_hand'}[n[:-2]])), i)]
        out.append((n, P.H[i], t))
    return out


def shots(V, q='L', wh=(1100, 900), draw=True, grey=False, tag='', M=None):
    c, z, w = plane(V, q); ims = []
    if grey and V.paint is None: V.paint = np.full((len(V.m['F']), 3), 190, np.uint8)
    for d in (z, -z):
        r = unit(np.cross((0, 1, 0), d)); u = np.cross(d, r); X = V.m['P'][w]; a, b = X @ r, X @ u; W = max(np.ptp(a), np.ptp(b)*wh[0]/wh[1])*1.06; t = r*(a.max()+a.min())/2+u*(b.max()+b.min())/2+d*(c @ d)
        # only the wing, so the body does not hide it
        F = V.m['F'][w[V.m['F']].any(1)]; p = V.paint
        if p is not None: V.paint = p[w[V.m['F']].any(1)]
        im, _ = V.shot(V.P.rest, t, d, W, wh, F=F, mark=False); V.paint = p; D = ImageDraw.Draw(im); s = lambda x: tuple(np.array([(x-t) @ r, -(x-t) @ u])*wh[0]/W+np.array(wh)/2)
        for n, h, e in bones(V) if draw else ():
            if n[-1] != q: continue
            k = (40, 130, 255) if 'membrane' in n else (235, 20, 20) if 'finger' in n else (255, 150, 0); h, e = s(h), s(e); D.line([h, e], fill=k, width=4); D.ellipse([h[0]-6, h[1]-6, h[0]+6, h[1]+6], fill=k, outline=(0, 0, 0))
            if 'finger' in n and n[-4:-2] == '03': D.text((e[0]+6, e[1]), n[12], fill=(0, 0, 0), font_size=26)
        D.text((6, 6), tag, fill=(255, 0, 0), font_size=22); ims.append(im)
    return ims


if __name__ == '__main__':
    a = sys.argv[1:]; o = {}
    while any(x.startswith('--') for x in a): i = next(i for i, x in enumerate(a) if x.startswith('--')); o[a[i][2:]] = a[i+1]; del a[i:i+2]
    ims = []
    for p in a[1].split(','): V = View(p); ims += shots(V, o.get('side', 'L'), draw=o.get('bones') != '0', grey=o.get('grey') == '1', tag='/'.join(pathlib.Path(p).parts[-3:-1]))
    sheet(ims, 2, a[0])
