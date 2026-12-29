"""Fast software viewer for rigged game GLBs (numba z-buffer, no Blender). Backfaces that are the first hit are painted magenta:
those pixels are what a one-sided material shows as a hole, and what a two-sided one shows as the inside of the model.
usage: py soft.py <out.jpg> <glb>[,<glb>...] <cell>[,<cell>...] [--mesh Proxy] [--zoom 1] [--cols 4] [--cull 1]
cell = clip@t:bone:dx/dy/dz:width[:rel]   bone empty = whole body, width = fraction of the body size, rel = direction follows the head"""
import os, sys, io, pathlib
os.environ.setdefault('DRAGONPIPE_SPECIES', 'dragon_j_adult')
import numpy as np, numba as nb
from PIL import Image, ImageDraw
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from glbskin import GlbRig
from mh_common import acc
from rigposes import Poser, skin, unit


@nb.njit(cache=True, fastmath=True)
def raster(S, F, H, W, cull):
    Z = np.full((H, W), 1e9); I = np.full((H, W), -1, np.int32); B = np.zeros((H, W, 2), np.float32); K = np.zeros((H, W), np.uint8)
    for f in range(len(F)):
        a, b, c = F[f]; ax, ay, bx, by, cx, cy = S[a, 0], S[a, 1], S[b, 0], S[b, 1], S[c, 0], S[c, 1]
        den = (bx-ax)*(cy-ay)-(by-ay)*(cx-ax)
        if abs(den) < 1e-12: continue
        back = den > 0                                   # y points down on screen, so CCW front faces are negative
        if cull and back: continue
        x0 = max(int(np.floor(min(ax, bx, cx))), 0); x1 = min(int(np.ceil(max(ax, bx, cx))), W-1); y0 = max(int(np.floor(min(ay, by, cy))), 0); y1 = min(int(np.ceil(max(ay, by, cy))), H-1)
        for y in range(y0, y1+1):
            for x in range(x0, x1+1):
                v = ((x-ax)*(cy-ay)-(y-ay)*(cx-ax))/den; w = ((bx-ax)*(y-ay)-(by-ay)*(x-ax))/den
                if v < -1e-6 or w < -1e-6 or v+w > 1.000001: continue
                z = S[a, 2]*(1-v-w)+S[b, 2]*v+S[c, 2]*w+(2e-5 if back else 0.)
                if z < Z[y, x]: Z[y, x] = z; I[y, x] = f; B[y, x, 0] = v; B[y, x, 1] = w; K[y, x] = back
    return Z, I, B, K


x2 = lambda a, b: a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0]


def bilinear(T, uv):
    """texture lookup like the game's sampler (nearest showed texel steps that the engine does not)"""
    H, W = T.shape[:2]; p = uv*(W, H)-.5; i = np.floor(p).astype(int); f = (p-i)[..., None]; g = lambda a, b: T[(i[:, 1]+b) % H, (i[:, 0]+a) % W].astype(float); return (g(0, 0)*(1-f[:, 0])+g(1, 0)*f[:, 0])*(1-f[:, 1])+(g(0, 1)*(1-f[:, 0])+g(1, 1)*f[:, 0])*f[:, 1]


class View:
    def __init__(s, path, mesh='Proxy'):
        s.G = G = GlbRig(path); s.P = Poser(G); s.path = path; s.root = np.zeros(3)
        s.key = next((k for k in G.meshes if k.endswith('_'+mesh)), None) or max(G.meshes, key=lambda k: len(G.meshes[k]['P'])); s.m = G.meshes[s.key]
        g = G.g; pr = g['meshes'][G.nodes[s.m['node']]['mesh']]['primitives'][0]; s.uv = acc(g, G.b, pr['attributes']['TEXCOORD_0']).astype(float)
        im = g['images'][g['textures'][g['materials'][pr['material']]['pbrMetallicRoughness']['baseColorTexture']['index']]['source']]; v = g['bufferViews'][im['bufferView']]
        s.tex = np.asarray(Image.open(io.BytesIO(G.b[v.get('byteOffset', 0):v.get('byteOffset', 0)+v['byteLength']])).convert('RGB')); s.size = float(np.ptp(s.m['P'], axis=0).max()); s._p = None; s.paint = None; s.mips = [s.tex]
        while s.mips[-1].shape[0] > 256: q = s.mips[-1].astype(np.uint16); s.mips.append(((q[::2, ::2]+q[1::2, ::2]+q[::2, 1::2]+q[1::2, 1::2])//4).astype(np.uint8))

    def bones(s, clip, t):
        if clip in s.G.anims: return s.P.clip(clip, t)
        if s._p is None: s._p = s.P.poses()
        return s._p[clip] if clip != 'rest' else s.P.rest

    def shot(s, M, tgt, d, width, wh=(480, 400), cull=False, Q=None, F=None, mark=True, ss=2):
        """M bone world matrices; returns (image, stats)"""
        W, H = wh[0]*ss, wh[1]*ss; F = s.m['F'] if F is None else F; Q = skin(s.m, M @ s.G.ibm) if Q is None else Q
        d = unit(d); r = unit(np.cross((0, 1, 0), d)); u = np.cross(d, r); k = W/width; R = Q-tgt; S_ = np.stack([R @ r*k+W/2, H/2-R @ u*k, -(R @ d)], 1)
        Z, I, B, K = raster(S_, F, H, W, cull); hit = I >= 0; f = F[I[hit]]; b = B[hit]; w = np.c_[1-b.sum(1), b]
        uv = (s.uv[f]*w[..., None]).sum(1); e = x2(s.uv[f[:, 1]]-s.uv[f[:, 0]], s.uv[f[:, 2]]-s.uv[f[:, 0]]); a2 = x2(S_[f[:, 1], :2]-S_[f[:, 0], :2], S_[f[:, 2], :2]-S_[f[:, 0], :2]); lod = np.log2(np.sqrt(np.median(np.abs(e)/(np.abs(a2)+1e-9)))*s.tex.shape[0]+1e-9); T = s.mips[int(np.clip(round(lod), 0, len(s.mips)-1))]; c = bilinear(T, uv)
        c = c if s.paint is None else s.paint[I[hit]].astype(float); n = np.cross(Q[f[:, 1]]-Q[f[:, 0]], Q[f[:, 2]]-Q[f[:, 0]]); n /= np.linalg.norm(n, axis=1)[:, None]+1e-12; l = np.abs(n @ unit(d+.6*u-.35*r)); c = np.minimum(c*(.55+.75*l[:, None])*1.15+8, 255)
        if mark: q = K[hit] > 0; c[q] = c[q]*.35+np.array([255, 0, 255])*.65
        im = np.full((H, W, 3), (70, 200, 90), np.uint8) if mark else np.full((H, W, 3), 205, np.uint8); im[hit] = c.astype(np.uint8)
        return Image.fromarray(im).resize(wh, Image.LANCZOS), dict(back=int((K[hit] > 0).sum())//ss**2, hit=int(hit.sum())//ss**2, I=I, K=K, Q=Q)

    def ids(s, m, spec, wh=(900, 750)):
        """(face ids seen from the front, face ids seen from behind) of any mesh dict on this skeleton; no shading, fast"""
        p = spec.split(':'); clip, t = p[0].split('@') if '@' in p[0] else (p[0], 0); M = s.bones(clip, float(t)); d = np.array([float(x) for x in p[2].split('/')]); h = s.P.ix['head']; A = M[h, :3, :3] @ s.P.rest[h, :3, :3].T; d = unit(A @ d if len(p) > 4 else d); Q = skin(m, M @ s.G.ibm); r = unit(np.cross((0, 1, 0), d)); u = np.cross(d, r)
        if p[1]: b, *o = p[1].split('+'); tgt = M[s.P.ix[b], :3, 3]+(A @ np.array([float(x) for x in o[0].split('/')])*s.size if o else 0); w = float(p[3])*s.size
        else: a, b = Q @ r, Q @ u; w = max(np.ptp(a), np.ptp(b)*wh[0]/wh[1])*1.03; tgt = r*(a.max()+a.min())/2+u*(b.max()+b.min())/2
        k = wh[0]/w; R = Q-tgt; Z, I, B, K = raster(np.stack([R @ r*k+wh[0]/2, wh[1]/2-R @ u*k, -(R @ d)], 1), m['F'], wh[1], wh[0], False); f = np.unique(I[(I >= 0) & (K == 0)]), np.unique(I[(I >= 0) & (K > 0)]); return f

    def cell(s, spec, wh=(480, 400), zoom=1., **k):
        p = spec.split(':'); clip, t = p[0].split('@') if '@' in p[0] else (p[0], 0); M = s.bones(clip, float(t)); d = np.array([float(x) for x in p[2].split('/')]); h = s.P.ix['head']; A = M[h, :3, :3] @ s.P.rest[h, :3, :3].T
        if len(p) > 4 and p[4] == 'rel': d = A @ d
        if p[1]:
            bone, *o = p[1].split('+'); tgt = M[s.P.ix[bone], :3, 3].copy()
            if o: tgt += A @ np.array([float(x) for x in o[0].split('/')])*s.size
            width = float(p[3])*s.size*zoom; Q = None
        else:
            Q = skin(s.m, M @ s.G.ibm); u_ = unit(d); r = unit(np.cross((0, 1, 0), u_)); u = np.cross(u_, r); a, b = Q @ r, Q @ u; width = max(np.ptp(a), np.ptp(b)*wh[0]/wh[1])*1.03*zoom; tgt = r*(a.max()+a.min())/2+u*(b.max()+b.min())/2+u_*(Q @ u_).mean()
        im, st = s.shot(M, tgt, d, width, wh, Q=Q, **k); ImageDraw.Draw(im).text((4, 3), f'{pathlib.Path(s.path).name[:-9]} {spec[:34]} b{st["back"]}', fill=(255, 40, 40)); return im, st


def sheet(ims, cols, path):
    w, h = ims[0].size; S = Image.new('RGB', (w*cols, h*-(-len(ims)//cols)))
    for i, im in enumerate(ims): S.paste(im, (i % cols*w, i//cols*h))
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True); S.save(path, quality=88)


ROOT = pathlib.Path(__file__).resolve().parents[2]
ADULTS = 'dragon_j_adult dragon_g_adult dragon_d_adult dragon_c_adult dragon_a_adult dragon_e_adult_v3 dragon_f_adult_v3 dragon_h_adult_v3 dragon_i_adult dragon_k_adult dragon_b_adult_v3'.split()
HATCH = 'dragon_j_hatchling dragon_g_hatchling_v3 dragon_d_hatchling dragon_c_hatchling_v3 dragon_a_hatchling dragon_e_hatchling_v3 dragon_f_hatchling dragon_h_hatchling dragon_i_hatchling'.split()
def glb(n): return n if n.endswith('.glb') else str(ROOT/f'work/{n}/final_v2/{n}_game.glb')


if __name__ == '__main__':
    a = sys.argv[1:]; o = {}
    while any(x.startswith('--') for x in a): i = next(i for i, x in enumerate(a) if x.startswith('--')); o[a[i][2:]] = a[i+1]; del a[i:i+2]
    names = [y for x in a[1].split(',') for y in ({'adults': ADULTS, 'hatch': HATCH}.get(x) or [x])]; ims = []; import cells as C; cells = [y for x in a[2].split(',') for y in (getattr(C, x) if hasattr(C, x) else [x])]
    for n in names:
        V = View(glb(n), o.get('mesh', 'Proxy'))
        for c in cells: ims.append(V.cell(c, wh=tuple(int(x) for x in o.get('wh', '480x400').split('x')), zoom=float(o.get('zoom', 1)), cull=o.get('cull') == '1', mark=o.get('mark', '1') == '1')[0])
    sheet(ims, int(o.get('cols', len(cells))), a[0])
