"""Draw a metric grid over an orthographic probe render. usage: python grid_overlay.py img out cx cy ortho step [axis_h axis_v]
cx,cy = world coords of image centre along the horizontal/vertical image axes; ortho = width in metres."""
import sys
from PIL import Image, ImageDraw
img = Image.open(sys.argv[1]).convert('RGB'); out = sys.argv[2]
cx, cy, ortho, step = map(float, sys.argv[3:7]); flip_h = len(sys.argv) > 7 and sys.argv[7] == 'flip'
W, H = img.size; s = ortho / W; d = ImageDraw.Draw(img)
import math
k0 = math.floor((cx - W / 2 * s) / step); k1 = math.ceil((cx + W / 2 * s) / step)
for k in range(k0, k1 + 1):
    x = k * step; u = W / 2 + (x - cx) / s * (-1 if flip_h else 1)
    d.line([(u, 0), (u, H)], fill=(255, 0, 0) if k == 0 else ((0, 120, 255) if k % 5 == 0 else (120, 200, 255)), width=1)
    if k % 5 == 0: d.text((u + 2, 2), f'{x:.2f}', fill=(255, 0, 0))
k0 = math.floor((cy - H / 2 * s) / step); k1 = math.ceil((cy + H / 2 * s) / step)
for k in range(k0, k1 + 1):
    y = k * step; v = H / 2 - (y - cy) / s
    d.line([(0, v), (W, v)], fill=(0, 120, 255) if k % 5 == 0 else (120, 200, 255), width=1)
    if k % 5 == 0: d.text((2, v + 2), f'{y:.2f}', fill=(255, 0, 0))
img.save(out)
