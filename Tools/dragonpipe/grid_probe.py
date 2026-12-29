"""Gridded orthographic probes of the SOURCE glb for reading coordinates by eye (0.1 m blue, 0.05 m light, red = axis).
usage: DRAGONPIPE_SPECIES=<sp> py grid_probe.py [hx hy hz]   -> WORK/probe/g_headF, g_headS, g_bodyF, g_bodyS .png
headF: x right, y up (target head, 0.8 m wide). headS: image right = -z (1.0 m). bodyF 1.2 m, bodyS 1.4 m."""
import sys, math, numpy as np
from PIL import ImageDraw, Image
import ortho
from mh_common import WORK, SRC
hx = [float(v) for v in sys.argv[1:4]] if len(sys.argv) >= 4 else [0, 0.25, 0.75]
views = [('headF', [0, 0, 1], hx, 0.8, (0, 1)), ('headS', [1, 0, 0], [0, hx[1], hx[2] - 0.15], 1.0, (2, -1)),
         ('bodyF', [0, 0, 1], [0, -0.25, 0.5], 1.2, (0, 1)), ('bodyS', [1, 0, 0], [0, -0.25, 0.35], 1.4, (2, -1))]
res = 1000; (WORK / 'probe').mkdir(exist_ok=True)
for n, ax, tg, w, (hi, sg) in views:
    path = WORK / 'probe' / f'g_{n}.png'
    ortho.render(SRC, [dict(axis=ax, target=tg, width=w, res=res, path=path, lit=True)])
    im = Image.open(path).convert('RGB'); d = ImageDraw.Draw(im); s = w / res; cx, cy = tg[hi], tg[1]; step = 0.05
    for val in np.arange(math.floor((cx - w / 2) / step) * step, cx + w / 2 + step, step):
        u = res / 2 + (val - cx) / s * sg; major = abs(val / 0.1 - round(val / 0.1)) < 1e-6
        d.line([(u, 0), (u, res)], fill=(255, 0, 0) if abs(val) < 1e-9 else ((0, 100, 255) if major else (150, 210, 255)))
        if major: d.text((u + 2, 2), f'{val:.1f}', fill=(255, 0, 0))
    for val in np.arange(math.floor((cy - w / 2) / step) * step, cy + w / 2 + step, step):
        v = res / 2 - (val - cy) / s; major = abs(val / 0.1 - round(val / 0.1)) < 1e-6
        d.line([(0, v), (res, v)], fill=(255, 0, 0) if abs(val) < 1e-9 else ((0, 100, 255) if major else (150, 210, 255)))
        if major: d.text((2, v + 2), f'{val:.1f}', fill=(255, 0, 0))
    im.save(path)
print('ok')
