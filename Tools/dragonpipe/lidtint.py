"""New skin for closed eyelids that do not match the face: small round scales painted in the median colour of the skin around the eye (free atlas block), laid on flat from the front.
usage: py lidtint.py <in.glb> <out.glb> [n=224] [scales=26] [rgb=r/g/b]"""
import sys, numpy as np
from scipy.spatial import cKDTree
from gfix import *
o = dict(a.split('=') for a in sys.argv[3:]); E = Edit(sys.argv[1]); T = E.maps['basecolor']; S = len(T); m = E.mesh[E.px]; n = int(o.get('n', 224)); g = int(o.get('scales', 26)); lid = [E.ix[k] for k in E.ix if k.startswith('eyelid')]
ball_ = {q: ball(E, m, q) for q in 'LR'}; near = np.min([np.linalg.norm(m['P']-b[0], axis=1)/b[1] for b in ball_.values()], 0); v = np.flatnonzero((E.dom(m) == E.ix['head']) & (near > 1.25) & (near < 2.2)); uv = np.clip((m['uv'][v]*S).astype(int), 0, S-1); C = T[uv[:, 1], uv[:, 0]].astype(float); C = np.array(o['rgb'].split('/'), float) if 'rgb' in o else np.median(C, 0); print('skin colour', C.round())
R = np.random.default_rng(3); i, j = np.meshgrid(np.arange(-1, g+1), np.arange(-1, g+1)); p = np.c_[(i+.5*(j % 2)).ravel(), j.ravel()]+.5+R.uniform(-.18, .18, (i.size, 2)); y, x = np.mgrid[:n, :n]; d, k = cKDTree(p).query(np.c_[x.ravel()+.5, y.ravel()+.5]*g/n, k=2); e = np.clip((d[:, 1]-d[:, 0])/.45, 0, 1)
t = np.clip(C*((.74+.34*e**.6)*(1+R.normal(0, .06, len(p))[k[:, 0]]))[:, None], 0, 255).reshape(n, n, 3).astype(np.uint8); a = 4; y, x = E.free(n+2*a, n+2*a); b = slice(y, y+n+2*a), slice(x, x+n+2*a)
for k in E.maps: E.maps[k][b] = np.pad(t, ((a, a), (a, a), (0, 0)), 'edge') if k == 'basecolor' else np.median(E.maps[k][uv[:, 1], uv[:, 0]], 0).astype(np.uint8) if k != 'normal' else (128, 128, 255)
for k, q in E.mesh.items():
    f = np.isin(E.dom(q)[q['F']], lid).all(1); i = q['F'][f].ravel(); r = len(q['P'])
    for w in ('P', 'N', 'J', 'W'): q[w] = np.r_[q[w], q[w][i]]
    P = q['P'][i]; side = np.where(P[:, 0] > 0, 0, 1); ce = np.stack([ball_['L'][0], ball_['R'][0]])[side]; ra = np.array([ball_['L'][1], ball_['R'][1]])[side]; e = (P-ce)/ra[:, None]; e /= np.linalg.norm(e, axis=1)[:, None]; lon, lat = np.arctan2(e[:, 0], e[:, 2]), np.arctan2(e[:, 1], np.hypot(e[:, 0], e[:, 2])+.2)
    q['uv'] = np.r_[q['uv'], np.c_[x+a+np.clip(lon/3.4+.5, 0, 1)*n, y+a+np.clip(.5-lat/3.4, 0, 1)*n]/S]; q['F'][f] = np.arange(len(i)).reshape(-1, 3)+r
E.save(sys.argv[2])
