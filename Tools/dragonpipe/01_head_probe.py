"""Splat the textured hero onto an orthographic front image of the head (exact pixel->metre map),
so eye and mouth contours can be traced in pixels.  X = x, Y = y, depth = max z (front-most)."""
import sys, numpy as np
from mh_common import *
from PIL import Image
X0, X1, Y0, Y1, PX = -0.34, 0.34, 0.02, 0.50, 0.0006   # metres, metres per pixel


def to_px(x, y): return (np.asarray(x) - X0) / PX, (Y1 - np.asarray(y)) / PX
def to_m(u, v): return X0 + np.asarray(u) * PX, Y1 - np.asarray(v) * PX


if __name__ == '__main__':
    p = np.load(WORK / 'p.npy'); c = np.load(WORK / 'vcol.npy'); nrm = np.load(WORK / 'n.npy')
    m = (p[:, 0] > X0) & (p[:, 0] < X1) & (p[:, 1] > Y0) & (p[:, 1] < Y1) & (p[:, 2] > 0.45) & (nrm[:, 2] > -0.2)
    q = p[m]; cc = c[m]
    W_ = int((X1 - X0) / PX); H_ = int((Y1 - Y0) / PX)
    u, v = to_px(q[:, 0], q[:, 1]); u = u.astype(int); v = v.astype(int)
    depth = np.full((H_, W_), -9.0); img = np.zeros((H_, W_, 3), np.uint8)
    o = np.argsort(q[:, 2])            # later (front) points overwrite
    for du in (0, 1):
        for dv in (0, 1):
            uu = np.clip(u[o] + du, 0, W_ - 1); vv = np.clip(v[o] + dv, 0, H_ - 1)
            img[vv, uu] = cc[o]; depth[vv, uu] = np.maximum(depth[vv, uu], q[o, 2])
    np.save(WORK / 'head_depth.npy', depth)
    Image.fromarray(img).save(QA / 'probe_head_front.png')
    # grid every 2 cm for reading coordinates
    g = img.copy()
    for x in np.arange(-0.34, 0.341, 0.02):
        uu = int(round((x - X0) / PX)); g[:, min(uu, W_ - 1)] = (255, 0, 0) if abs(x) < 1e-6 else (0, 160, 255)
    for y in np.arange(0.02, 0.501, 0.02):
        vv = int(round((Y1 - y) / PX)); g[min(vv, H_ - 1), :] = (0, 160, 255)
    Image.fromarray(g).save(QA / 'probe_head_front_grid.png')
    print(W_, H_)
