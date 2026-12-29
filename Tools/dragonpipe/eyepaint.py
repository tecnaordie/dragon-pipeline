"""Clean high-resolution eye: every eyeball triangle of every LOD gets a radial map around the gaze and a freshly painted patch in a free atlas block.
usage: py eyepaint.py <model> <in.glb> <out.glb>   (needs <model>/_work/face_meta.json; run after lid_rebuild.py, before seal.py)"""
import sys, json, pathlib, numpy as np
from gfix import *
CFG = dict(dragon_k_hatchling=dict(iris=(216, 150, 58), edge=(120, 66, 22), sclera=(244, 214, 140), pupil=(12, 12, 20), inward=.6),
           dragon_b_hatchling=dict(iris=(176, 176, 44), edge=(84, 92, 22), sclera=(226, 226, 120), pupil=(12, 14, 8), inward=.6),
           dragon_i_hatchling=dict(iris=(146, 44, 176), edge=(96, 26, 130), sclera=(238, 236, 232), pupil=(14, 10, 20), inward=1., rim=((112, 80, 48), 1.2)))


def paint(n, c, lights, IR, PR, span):
    """lights = catch-light centres in patch units (radians around the gaze)"""
    k = 3; g = (np.arange(n*k)+.5)/(n*k)*2*span-span; X, Y = np.meshgrid(g, -g); t = np.hypot(X, Y); a = np.arctan2(Y, X); s = lambda e, w: np.clip((t-e)/w+.5, 0, 1)[..., None]; C = lambda q: np.array(q, float)
    x = np.clip((t-PR)/(IR-PR), 0, 1)[..., None]; fib = (np.sin(a*37+3*np.sin(a*5))*.5+np.sin(a*61+1.7)*.5)[..., None]
    im = C(c['iris'])*(1.12-.12*x)*(1+.09*fib*(1-x)); im = im*(1-x**3)+C(c['edge'])*x**3; im = im*(1-s(IR, .05))+C(c['sclera'])*(1-.18*np.clip((t-IR)/.9, 0, 1))[..., None]*s(IR, .05); im = im*s(PR, .035)+C(c['pupil'])*(1-s(PR, .035))
    if 'rim' in c: im = im*(1-s(c['rim'][1], .02))+C(c['rim'][0])*s(c['rim'][1], .02)      # eyeball parts that peek out beside the lid take the lid colour
    for (p, q), r in lights: w = np.clip((np.hypot(X-p, Y-q)-r)/.03+.5, 0, 1)[..., None]; im = im*w+C((255, 255, 250))*(1-w)
    return im.reshape(n, k, n, k, 3).mean((1, 3)).round().clip(0, 255).astype(np.uint8)


def run(model, src, dst, n=176, span=1.45, pad=4):
    E = Edit(src); c = CFG[model]; D = json.load(open(pathlib.Path(__file__).resolve().parents[2]/f'work/{model}/_work/face_meta.json'))['eyes']; S = E.maps['basecolor'].shape[0]
    for q in 'LR':
        e = D[q]; g = np.array(e['gaze'])*c['inward']+np.array(e['lid_fwd'])*(1-c['inward']); g /= np.linalg.norm(g); r = np.cross((0, 1, 0), g); r /= np.linalg.norm(r); u = np.cross(g, r); y, x = E.free(n+2*pad, n+2*pad)
        lt = [((d @ r, d @ u), rad) for d, rad in ((np.array([-.20, .24, 0]), .085), (np.array([.17, -.20, 0]), .036))]; im = np.pad(paint(n, c, lt, e['iris_rad'], e['pupil_rad'], span), ((pad, pad), (pad, pad), (0, 0)), 'edge'); b = slice(y, y+n+2*pad), slice(x, x+n+2*pad); E.maps['basecolor'][b] = im; E.maps['orm'][b] = E.maps['orm'][b]*0+np.array([255, 30, 0], np.uint8); E.maps['normal'][b] = (128, 128, 255)
        for name, m in E.mesh.items():
            ctr, _ = ball(E, m, q); f = np.flatnonzero((E.dom(m)[m['F']] == E.ix['eye_'+q]).all(1)); v, i = np.unique(m['F'][f], return_inverse=True); o = len(m['P']); d = m['P'][v]-ctr; d /= np.linalg.norm(d, axis=1)[:, None]; t = np.arccos((d @ g).clip(-1, 1)); a = np.arctan2(d @ u, d @ r); t = t.clip(0, span*.99); m['F'][f] = i.reshape(-1, 3)+o
            for k in ('P', 'N', 'J', 'W'): m[k] = np.r_[m[k], m[k][v]]
            m['uv'] = np.r_[m['uv'], np.c_[x+pad+(np.cos(a)*t/span+1)/2*n, y+pad+(1-np.sin(a)*t/span)/2*n]/S]; print(name, q, 'eye triangles', len(f))
    E.save(dst)


if __name__ == '__main__': run(*sys.argv[1:4])
