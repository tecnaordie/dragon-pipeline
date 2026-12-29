"""Contact sheet of whole clips with ONE camera per clip and view (so jumps, sinking and sliding are visible). Ground line in red for clips near the floor.
usage: py clip_strip.py <out.jpg> <glb> <clip[@dx/dy/dz]>[,...] [--n 10] [--wh 240x220] [--mesh LOD1]"""
import sys, numpy as np
from soft import View, sheet, skin, unit, pathlib
from PIL import ImageDraw
def strip(V, clip, d, n, wh):
    T = np.linspace(0, V.G.duration(clip), n); M = [V.bones(clip, float(t)) for t in T]; Qs = [skin(V.m, m @ V.G.ibm) for m in M]; d = unit(np.array(d, float)); r = unit(np.cross((0, 1, 0), d)); u = np.cross(d, r); A = np.concatenate(Qs); g = V.P.H[0, 1]; A = np.r_[A, [[0, g, 0]]] if A[:, 1].min()-g < .1*V.size else A
    a, b = A @ r, A @ u; w = max(np.ptp(a), np.ptp(b)*wh[0]/wh[1])*1.04; tgt = r*(a.max()+a.min())/2+u*(b.max()+b.min())/2+d*(A @ d).mean(); out = []
    for t, m, q in zip(T, M, Qs):
        im, _ = V.shot(m, tgt, d, w, wh, Q=q, mark=False); D = ImageDraw.Draw(im); y = wh[1]/2-(np.array([0, g, 0])-tgt) @ u*wh[0]/w; D.line((0, y, wh[0], y), fill=(255, 60, 60)); D.text((4, 3), f'{pathlib.Path(V.path).name[:-9]} {clip} f{t*30:.0f}', fill=(200, 0, 0)); out.append(im)
    return out
if __name__ == '__main__':
    a = sys.argv[1:]; o = {}
    while any(x.startswith('--') for x in a): i = next(i for i, x in enumerate(a) if x.startswith('--')); o[a[i][2:]] = a[i+1]; del a[i:i+2]
    V = View(a[1], o.get('mesh', 'LOD1')); n = int(o.get('n', 10)); wh = tuple(int(x) for x in o.get('wh', '240x220').split('x')); ims = []
    for c in a[2].split(','): c, _, d = c.partition('@'); ims += strip(V, c, [float(x) for x in (d or '1/.12/.35').split('/')], n, wh)
    sheet(ims, n, a[0])
