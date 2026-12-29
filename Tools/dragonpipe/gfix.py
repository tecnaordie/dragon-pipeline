"""Edit a finished game GLB in place of its parts: all LODs, same skeleton, clips and materials.
E = Edit(path); E.mesh[name] = dict(P, N, uv, J, W, F); E.maps = dict(basecolor, orm, normal) uint8 arrays; E.save(path)"""
import sys, io, copy, pathlib, numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]/'dragonpipe_adult'))
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from glbskin import GlbRig
from mh_common import read, write, acc, add_acc
from adult_eyes import compact, image
from topo import weld, shells, open_edges, loops
LODS = ('Proxy', 'LOD1', 'LOD2', 'LOD3')


class Edit:
    def __init__(s, path):
        s.G = GlbRig(path); s.g, b = read(path); s.b = bytearray(b); s.ix = {n: i for i, n in enumerate(s.G.jnames)}; s.H = np.stack([np.linalg.inv(m) for m in s.G.ibm])[:, :3, 3]; s.mesh = {}; s.touched = False
        for n, m in s.G.meshes.items():
            at = s.g['meshes'][s.g['nodes'][m['node']]['mesh']]['primitives'][0]['attributes']
            s.mesh[n] = dict(P=m['P'].copy(), N=acc(s.g, s.b, at['NORMAL']).astype(float).copy(), uv=acc(s.g, s.b, at['TEXCOORD_0']).astype(float).copy(), J=m['J'].copy(), W=m['W'].copy(), F=m['F'].copy(), node=m['node'])
        s.order = [i['name'].rsplit('_', 1)[1] for i in s.g['images']]; s.maps = {k: image(s.g, s.b, i) for i, k in enumerate(s.order)}; s.old = {k: v.copy() for k, v in s.maps.items()}; s.size = float(np.ptp(s.mesh[s.px]['P'], axis=0).max())

    @property
    def px(s): return next(k for k in s.mesh if k.endswith('_Proxy'))

    def dom(s, m): return m['J'][np.arange(len(m['P'])), m['W'].argmax(1)]

    def add(s, m, P, uv, J, W, F, both=False):
        """append triangles with flat-ish own normals"""
        if not len(F): return
        n = np.zeros_like(P); fn = np.cross(P[F[:, 1]]-P[F[:, 0]], P[F[:, 2]]-P[F[:, 0]])
        w = weld(P); a = np.zeros((w.max()+1, 3))
        for k in range(3): np.add.at(a, w[F[:, k]], fn)
        n = a[w]; n /= np.linalg.norm(n, axis=1)[:, None]+1e-12
        if both: s.add(m, P, uv, J, W, F[:, ::-1])
        o = len(m['P']); m['P'] = np.r_[m['P'], P]; m['N'] = np.r_[m['N'], n]; m['uv'] = np.r_[m['uv'], uv]; m['J'] = np.r_[m['J'], J]; m['W'] = np.r_[m['W'], W]; m['F'] = np.r_[m['F'], F+o]

    def drop(s, m, mask):
        """remove faces, then unused vertices"""
        F = m['F'][~mask]; u, i = np.unique(F, return_inverse=True); m['F'] = i.reshape(-1, 3)
        for k in ('P', 'N', 'uv', 'J', 'W'): m[k] = m[k][u]

    def occupancy(s, grow=5):
        S = s.maps['basecolor'].shape[0]; im = Image.new('L', (S, S)); d = ImageDraw.Draw(im)
        for m in s.mesh.values():
            for t in (m['uv']*S)[m['F']]: d.polygon([tuple(x) for x in t], fill=1, outline=1)
        o = ndi.binary_dilation(np.asarray(im) > 0, iterations=grow) if grow else np.asarray(im) > 0; o[:4] = o[-4:] = True; o[:, :4] = o[:, -4:] = True; return o

    def free(s, h, w):
        """top-left pixel of an unused h x w block"""
        I = np.pad(np.cumsum(np.cumsum(s.occupancy(), 0, dtype=np.int32), 1, dtype=np.int32), ((1, 0), (1, 0))); E = (I[h:, w:]-I[:-h, w:]-I[h:, :-w]+I[:-h, :-w]) == 0; assert E.any(), 'no free atlas block'
        return np.unravel_index(E.argmax(), E.shape)

    def save(s, path):
        g0, b0 = s.g, s.b; g = s.g = copy.deepcopy(g0); s.b = bytearray(b0); new = {}
        for m in s.mesh.values():
            pr = g['meshes'][g['nodes'][m['node']]['mesh']]['primitives'][0]; W = m['W']/m['W'].sum(1, keepdims=True); at = pr['attributes']
            at['POSITION'] = add_acc(g, s.b, m['P'].astype(np.float32), 5126, 'VEC3', True); at['NORMAL'] = add_acc(g, s.b, m['N'].astype(np.float32), 5126, 'VEC3'); at['TEXCOORD_0'] = add_acc(g, s.b, m['uv'].astype(np.float32), 5126, 'VEC2')
            at['JOINTS_0'] = add_acc(g, s.b, m['J'].astype(np.uint16), 5123, 'VEC4'); at['WEIGHTS_0'] = add_acc(g, s.b, W.astype(np.float32), 5126, 'VEC4'); pr['indices'] = add_acc(g, s.b, m['F'].astype(np.uint32).ravel(), 5125, 'SCALAR', target=34963)
        for i, k in enumerate(s.order):
            if not np.array_equal(s.maps[k], s.old[k]): f = io.BytesIO(); Image.fromarray(s.maps[k]).save(f, 'PNG'); new[g['images'][i]['bufferView']] = f.getvalue()
        write(path, g, compact(g, s.b, new)); s.g, s.b = g0, b0


def ball(E, m, q):
    """eyeball centre and radius from its own vertices"""
    P = m['P'][E.dom(m) == E.ix['eye_'+q]]; s = np.linalg.lstsq(np.c_[2*P, np.ones(len(P))], (P**2).sum(1), rcond=None)[0]; return s[:3], float(np.sqrt(s[3]+s[:3] @ s[:3]))
