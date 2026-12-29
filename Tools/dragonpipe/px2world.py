"""Convert pixels read on qa/wing_overlay_<side>.png into world points (in the wing plane).
usage: px2world.py <side> x,y [x,y ...]   (prints JSON list). Same plane/frame as wing_overlay.py."""
import sys, json, numpy as np
from ortho import basis, WORK
sk = json.load(open(WORK / 'skeleton.json')); side = sys.argv[1]
wb = [b for b in sk if b['name'].startswith('wing_') and b['name'].endswith('_' + side)]
pts = np.array([b['head'] for b in wb] + [b['tail'] for b in wb]); c = pts.mean(0)
n = np.linalg.svd(pts - c)[2][2]
if n[0] * (1 if side == 'L' else -1) < 0: n = -n
right, up, axis = basis(n); res, width = 1100, 1.35; sc = res / width
out = []
for a in sys.argv[2:]:
    x, y = map(float, a.split(',')); out.append((c + (x - res / 2) / sc * right - (y - res / 2) / sc * up).round(4).tolist())
print(json.dumps(out))
