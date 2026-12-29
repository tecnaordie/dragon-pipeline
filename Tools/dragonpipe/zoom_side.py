"""Gridded side zoom of the source head for reading mouth/eye coordinates. usage: py zoom_side.py <y> <z> <width m> [x]   (x: ortho view side +x; default +x)  -> WORK/probe/z_headS.png
Grid 1 cm (light) / 5 cm (dark with labels); image right = -z."""
import sys, numpy as np
from PIL import ImageDraw, Image
import ortho
from mh_common import WORK, SRC
y, z, w = (float(v) for v in sys.argv[1:4]); tg = [0, y, z]; res = 1000
path = WORK / 'probe' / 'z_headS.png'
ortho.render(SRC, [dict(axis=[1, 0, 0], target=tg, width=w, res=res, path=path, lit=True)])
im = Image.open(path).convert('RGB'); d = ImageDraw.Draw(im); s = w / res
for val in np.arange(round((z - w / 2) * 100) / 100, z + w / 2, 0.01):
    u = res / 2 - (val - z) / s; maj = abs(val * 20 - round(val * 20)) < 1e-6
    d.line([(u, 0), (u, res)], fill=(0, 100, 255) if maj else (170, 220, 255))
    if maj: d.text((u + 2, 2), f'{val:.2f}', fill=(255, 0, 0))
for val in np.arange(round((y - w / 2) * 100) / 100, y + w / 2, 0.01):
    v = res / 2 - (val - y) / s; maj = abs(val * 20 - round(val * 20)) < 1e-6
    d.line([(0, v), (res, v)], fill=(0, 100, 255) if maj else (170, 220, 255))
    if maj: d.text((2, v + 2), f'{val:.2f}', fill=(255, 0, 0))
im.save(path); print(path)
