"""Closes notches under a shut eye: a plain grey-skin sheet (one texel of the lid) is laid between the eyeball and the lower eyelid and follows the lid bone. Proxy only; run lod_rebuild.py afterwards.
usage: py lidlong.py <in.glb> <out.glb> [start=5] [most=22] [lift=1.012] [mesh=Proxy|LOD2|LOD3: run it again on a finished file if the LOD lost the sheet]   start, most = degrees below the lid rim; keep most small: a deeper sheet comes out in the mouth roof; lift = radius of the sheet in eye radii"""
import sys, numpy as np
from gfix import *
o = dict(a.split('=') for a in sys.argv[3:]); s, most, lift = float(o.get('start', 5)), float(o.get('most', 22)), float(o.get('lift', 1.012)); E = Edit(sys.argv[1]); m = E.mesh[next(k for k in E.mesh if k.endswith(o.get('mesh', 'Proxy')))]; T = E.maps['basecolor']; S = len(T)
for q in 'LR':
    c, r = ball(E, m, q); b = E.ix['eyelid_lower_'+q]; v = np.flatnonzero(E.dom(m) == b); d = m['P'][v]-c; lat = np.degrees(np.arcsin(d[:, 1]/np.linalg.norm(d, axis=1))); lon = np.arctan2(d[:, 0], d[:, 2]); x = np.linspace(lon.min(), lon.max(), 29); g = np.array([lat[abs(lon-i) < .12].max() if (abs(lon-i) < .12).any() else np.nan for i in x]); g = np.interp(x, x[~np.isnan(g)], g[~np.isnan(g)])
    z = np.linspace(s, most, 9); L, Z = np.meshgrid(x, z); a = np.radians(np.maximum(g[None]-Z, -88)); N = np.stack([np.cos(a)*np.sin(L), np.sin(a), np.cos(a)*np.cos(L)], -1).reshape(-1, 3)
    uv = m['uv'][v]; C = T[tuple(np.clip((uv[:, ::-1]*S).astype(int), 0, S-1).T)].astype(float); t = uv[np.linalg.norm(C-np.median(C, 0), axis=1).argmin()]; i = np.arange(8*29).reshape(8, 29)[:, :-1].ravel(); F = np.r_[np.c_[i, i+29, i+1], np.c_[i+1, i+29, i+30]]; n = len(m['P']); k = len(N)
    if (np.cross(N[F[:, 1]]-N[F[:, 0]], N[F[:, 2]]-N[F[:, 0]])*N[F[:, 0]]).sum() < 0: F = F[:, ::-1]
    J = np.zeros((k, 4), m['J'].dtype); J[:, 0] = b; m['P'] = np.r_[m['P'], c+N*r*lift]; m['N'] = np.r_[m['N'], N]; m['uv'] = np.r_[m['uv'], np.repeat(t[None], k, 0)]; m['J'] = np.r_[m['J'], J]; m['W'] = np.r_[m['W'], np.eye(4)[np.zeros(k, int)]]; m['F'] = np.r_[m['F'], F+n]; print(q, 'sheet triangles', len(F))
E.save(sys.argv[2])
