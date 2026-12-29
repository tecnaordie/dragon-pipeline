"""Closed mouth for a model whose lining is made of loose plates (dragon_g_adult): a wide throat bowl behind the lip corners replaces the narrow curtain, the tongue gets a root,
grey/skin texels inside the mouth become gum, and every face the open mouth still shows from behind gets a red reversed copy.
Only the Proxy is edited: run lod_rebuild.py afterwards.   usage: py mouth_close.py <in.glb> <out.glb> [wide=.087] [z=.784] [y=.292] [ry=.012] [depth=.075] [floor=.232]"""
import os, sys
os.environ.setdefault('DRAGONPIPE_SPECIES', 'dragon_j_adult')
import numpy as np
from gfix import *
from soft import View
from tooth_clean import texcol
J = 'roar@{}:jaw+0/0/.05:{}:{}:rel'
DIRS = ['{:.3f}/{:.3f}/{:.3f}'.format(np.sin(a)*np.cos(e), np.sin(e), np.cos(a)*np.cos(e)) for e in np.radians(range(-75, 46, 15)) for a in np.radians(range(-105, 106, 15))]      # every direction the open mouth can be seen from
VIEWS = [J.format(t, d, .12) for t in (.3, .6, .9, 1.2) for d in DIRS]+[f'idle:jaw+0/0/.05:{d}:.12:rel' for d in DIRS]
R_ = np.random.default_rng(1)                                                 # narrow gaps beside the tongue show the hollow neck only from a few directions: many random ones
VIEWS2 = ['{}:jaw+0/0/.05:{:.3f}/{:.3f}/{:.3f}:.1:rel'.format(c, np.sin(a)*np.cos(e), np.sin(e), np.cos(a)*np.cos(e)) for c, a, e in zip(R_.choice(['roar@.4', 'roar@.7', 'roar@.95', 'roar@1.1', 'roar@1.25', 'roar@1.4', 'idle', 'eat_headshake@.3', 'eat_headshake@.5'], 1600), np.radians(R_.uniform(-105, 105, 1600)), np.radians(R_.uniform(-75, 45, 1600)))]


def split(m, f, uv):
    """faces f get their own vertices and the uv (k,3,2)"""
    v = m['F'][f].ravel(); o = len(m['P']); m['F'][f] = np.arange(len(v)).reshape(-1, 3)+o
    for k in ('P', 'N', 'J', 'W'): m[k] = np.r_[m[k], m[k][v]]
    m['uv'] = np.r_[m['uv'], uv.reshape(-1, 2)]


def main(src, dst, wide=.087, z=.784, y=.292, ry=.012, depth=.075, floor=.232):
    E = Edit(src); V = View(src); m = E.mesh[E.px]; S = len(E.maps['basecolor']); hd, jb = E.ix['head'], E.ix['jaw']
    py, px = E.free(72, 24); t = np.clip((np.arange(72)-4)/64, 0, 1)[:, None]; E.maps['basecolor'][py:py+72, px:px+24] = (np.array([186, 50, 48])*(1-t)+np.array([52, 9, 13])*t)[:, None].round().astype(np.uint8); E.maps['orm'][py:py+72, px:px+24] = (200, 110, 0); E.maps['normal'][py:py+72, px:px+24] = (128, 128, 255)
    red = lambda q: np.stack([np.full(np.shape(q), (px+12)/S), (py+4+64*np.clip(q, 0, 1))/S], -1); shade = lambda P: red(np.clip((z+.075-P[:, 2])/.14, .05, 1))
    w = weld(m['P']); s = shells(w, m['F']); sf = s[m['F'][:, 0]]; big = np.bincount(sf).argmax()
    old = [k for k in range(s.max()+1) if k != big and 400 < (sf == k).sum() < 600 and np.abs(m['P'][s == k][:, 0]).max() < .05 and (m['W'][s == k]*np.isin(m['J'][s == k], [hd, jb])).sum(1).mean() > .9]; assert len(old) == 1, old; E.drop(m, np.isin(sf, old))
    w = weld(m['P']); s = shells(w, m['F']); sf = s[m['F'][:, 0]]; big = np.bincount(sf).argmax(); c = texcol(E, m, m['F']); C = m['P'][m['F']].mean(1)
    gum = [k for k in range(s.max()+1) if k != big and 65 < (sf == k).sum() < 200 and np.median(texcol(E, m, m['F'][sf == k])[..., 1]) < 90 and (m['W'][s == k]*(m['J'][s == k] == jb)).sum(1).mean() > .5]; k = np.isin(sf, gum); split(m, np.flatnonzero(k), shade(m['P'][m['F'][k].ravel()])); print('lower gum shells', gum)
    box = (np.abs(C[:, 0]) < .13) & (C[:, 1] > .23) & (C[:, 1] < .34) & (C[:, 2] > .7) & (C[:, 2] < .9); n = np.cross(m['P'][m['F'][:, 1]]-m['P'][m['F'][:, 0]], m['P'][m['F'][:, 2]]-m['P'][m['F'][:, 0]]); n /= np.linalg.norm(n, axis=1)[:, None]+1e-12; med = np.median(c, 1); lum = med[:, 1] > .42*med[:, 0]
    grey = (sf == big) & (box & (med[:, 0] < 1.35*med[:, 2]) | (n[:, 1] > .1) & lum & (np.abs(C[:, 0]) < .062) & (C[:, 1] < .285) & (C[:, 1] > .2) & (C[:, 2] > .73) & (C[:, 2] < .9)); split(m, np.flatnonzero(grey), shade(m['P'][m['F'][grey].ravel()])); print('grey faces to gum', grey.sum())
    nx, ny = 33, 17; X, v = [q.ravel() for q in np.meshgrid(np.linspace(-1, 1, nx), np.linspace(-1, 1, ny))]; k = np.sqrt(np.clip(1-X**4, 0, 1)); f = v*np.pi/2; P = np.c_[X*wide, y+np.sin(f)*ry*(.3+.7*k), z-np.cos(f)*depth*k]; P[-nx:, 2] += .03*k[-nx:]; a = np.clip(.5+v*.75, 0, 1); Jn = np.zeros((len(P), 4), int); W = np.zeros((len(P), 4)); Jn[:, 0], Jn[:, 1] = hd, jb; W[:, 0], W[:, 1] = a, 1-a; i = (np.arange(ny-1)[:, None]*nx+np.arange(nx-1)).ravel(); E.add(m, P, red(.35+.65*np.cos(f)*k), Jn, W, np.r_[np.c_[i, i+1, i+nx+1], np.c_[i, i+nx+1, i+nx]])
    ton = np.isin(E.dom(m), [i for i, q in enumerate(E.G.jnames) if q.startswith('tongue')]); T = np.flatnonzero(ton); Q = m['P'][T]; zs = np.linspace(Q[:, 2].min()+.012, Q[:, 2].max()-.028, 14); ring = []      # root of the tongue: a solid wall from its underside to the floor of the jaw
    for q in zs:
        b = np.argsort(np.abs(Q[:, 2]-q))[:8]; ring.append((np.abs(Q[b, 0]).max()*.65, Q[b, 1].min()+.002, q))
    R = np.array(ring); R = np.r_[np.c_[-R[:, 0], R[:, 1:]], np.c_[R[:, 0], R[:, 1:]][::-1]]; n = len(R); near = T[((Q[None]-R[:, None])**2).sum(2).argmin(1)]; B = np.c_[R[:, 0], np.full(n, floor), R[:, 2]]; Jb = np.zeros((n, 4), int); Jb[:, 0] = jb; Wb = np.tile([1., 0, 0, 0], (n, 1)); i = np.arange(n); j = (i+1) % n; F = np.r_[np.c_[i, j, j+n], np.c_[i, j+n, i+n]]; E.add(m, np.r_[R, B], np.r_[red(np.full(n, .1)), red(np.full(n, .7))], np.r_[m['J'][near], Jb], np.r_[m['W'][near], Wb], F, True)
    deep = lambda P: np.where((np.abs(P[:, :1]) < .075) & (P[:, 2:] < z+.02), red(np.full(len(P), .97)), shade(P))      # the backs seen past the tongue are one dark throat, not slats
    for q in (VIEWS, VIEWS2): backs(E, V, m, deep, q)
    E.save(dst)


def backs(E, V, m, shade, views):
    C = m['P'][m['F']].mean(1); box = C[:, 2] > .3; b = np.unique(np.concatenate([V.ids(m, q)[1] for q in views])); b = b[box[b]]; v = m['F'][b][:, ::-1].ravel(); o = len(m['P'])      # reversed red copies
    for k in ('P', 'J', 'W'): m[k] = np.r_[m[k], m[k][v]]
    m['N'] = np.r_[m['N'], -m['N'][v]]; m['uv'] = np.r_[m['uv'], shade(m['P'][v])]; m['F'] = np.r_[m['F'], np.arange(len(v)).reshape(-1, 3)+o]; print('red backs', len(b), 'faces', len(m['F']))


if __name__ == '__main__': main(sys.argv[1], sys.argv[2], **{k: float(v) for k, v in (a.split('=') for a in sys.argv[3:])})
