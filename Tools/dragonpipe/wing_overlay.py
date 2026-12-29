"""Wing QA by eye: render the body along the wing-plane normal and draw the wing bones on top.
usage: wing_overlay.py [L|R ...]   -> qa/wing_overlay_<side>.png
Check: the wrist is the knuckle where the arm bone ends, every finger chain follows its rib to the membrane tip, membrane helpers end in the notches."""
import sys, json, numpy as np
from PIL import Image, ImageDraw
from ortho import render, basis, WORK, QA, read
from mh_common import NAME

sk = json.load(open(WORK / 'skeleton.json'))
for side in (sys.argv[1:] or ['L', 'R']):
    wb = [b for b in sk if b['name'].startswith('wing_') and b['name'].endswith('_' + side)]
    pts = np.array([b['head'] for b in wb] + [b['tail'] for b in wb]); c = pts.mean(0)
    u, s, vt = np.linalg.svd(pts - c); n = vt[2]
    if n[0] * (1 if side == 'L' else -1) < 0: n = -n
    res, width = 1100, 1.35
    path = QA / f'wing_overlay_{side}.png'
    render(WORK / 'body_cut.glb', [dict(axis=n.tolist(), target=c.tolist(), width=width, res=res, path=path, lit=True)])
    im = Image.open(path).convert('RGB'); im = Image.blend(im, Image.new('RGB', im.size, (255, 255, 255)), 0.35); d = ImageDraw.Draw(im)
    right, up, axis = basis(n); frame = np.stack([right, -up, axis], 1); sc = res / width
    pr = lambda p: tuple((((np.asarray(p) - c) @ frame)[:2] * sc + res / 2).tolist())
    for b in wb:
        nm = b['name']; col = (0, 150, 255) if 'membrane' in nm else (230, 30, 30) if 'finger' in nm else (255, 140, 0) if nm.startswith(('wing_upper', 'wing_fore', 'wing_hand')) else (150, 0, 200)
        h, t = pr(b['head']), pr(b['tail']); d.line([h, t], fill=col, width=3); d.ellipse([h[0] - 4, h[1] - 4, h[0] + 4, h[1] + 4], outline=col)
        if nm.endswith(('_03_' + side, 'upperarm_' + side, 'forearm_' + side, 'hand_' + side)): d.text((t[0] + 4, t[1] - 4), nm.replace('wing_', '').replace('_' + side, ''), fill=(0, 0, 0))
    im.save(path); print('wrote', path)
