"""Draw the skeleton over the orthographic probe renders (front/side/top, 2 m wide, 1000 px)."""
import sys, json, numpy as np
from mh_common import *
from PIL import Image, ImageDraw
Bn = json.load(open(WORK / 'skeleton.json'))
K = CFG["body_width"] / 1000
COL = {'seg': (230, 30, 30), 'loc': (40, 90, 255), 'lid': (0, 170, 0), 'rigid': (230, 200, 0), 'none': (0, 0, 0)}
views = {'front': lambda q: (500 + q[0] / K, 500 - q[1] / K), 'side': lambda q: (500 - q[2] / K, 500 - q[1] / K),
         'top': lambda q: (500 - q[0] / K, 500 - q[2] / K)}
tiles = []
for v, f in views.items():
    im = Image.open(WORK / 'probe' / f'body_{v}.png').convert('RGB'); im = Image.blend(im, Image.new('RGB', im.size, (255, 255, 255)), 0.45)
    d = ImageDraw.Draw(im)
    for b in Bn:
        h, t = f(b['head']), f(b['tail']); c = COL[b['kind']]
        d.line([h, t], fill=c, width=3 if b['kind'] == 'seg' else 2); d.ellipse([h[0] - 3, h[1] - 3, h[0] + 3, h[1] + 3], outline=c)
    im.save(QA / f'overlay_{v}.png'); tiles.append(im)
sheet = Image.new('RGB', (2000, 1000), 'white')
sheet.paste(tiles[0].resize((1000, 1000)), (0, 0)); sheet.paste(tiles[1].resize((1000, 1000)), (1000, 0))
sheet.save(QA / 'overlay_sheet.png')
