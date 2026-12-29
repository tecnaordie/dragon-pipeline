"""Cut the eye openings and a closed-mouth slit into the hero body.
Only triangles crossing or inside the cut regions change. Crossing triangles are clipped on the phi=0 level set;
new vertices interpolate position, normal and UV with the same t, so the texture does not shift.
Texture/image bytes are copied unchanged. Output: WORK/body_cut.glb, WORK/face_rims.npz, qa/face_cut.json"""
import sys, json, time, numpy as np
from mh_common import *
import shapely
from collections import defaultdict
import scipy.sparse as sp, scipy.sparse.csgraph as cg
t0 = time.time()
C = json.load(open(WORK / 'face_contours.json'))
g, b, p, n, uv, f = source()
p = p.astype(np.float64); n = n.astype(np.float64); uv = uv.astype(np.float64)
attrs = np.column_stack([p, n, uv])
phi = np.full(len(p), -1.0); pid = np.full(len(p), -1, np.int8)
REG = ['eye_L', 'eye_R', 'mouth']


def front_mask(depth, a, bb, cell=0.002, keep=0.02):
    """True for vertices within `keep` of the front-most depth in their (a,b) cell"""
    ia = np.floor(a / cell).astype(np.int64); ib = np.floor(bb / cell).astype(np.int64)
    key = (ia - ia.min()) * 100000 + (ib - ib.min())
    uk, inv = np.unique(key, return_inverse=True)
    mx = np.full(len(uk), -9.0); np.maximum.at(mx, inv, depth)
    # dilate the max over neighbours so grazing parts are judged by the local front surface
    return depth > mx[inv] - keep


# ---------------- eyes
for ri, side in enumerate(('L', 'R')):
    e = C[f'eye_{side}']; cs, w, up, right, tg = (np.array(e[k]) for k in ('cs', 'w', 'up', 'right', 'target'))
    poly = shapely.Polygon(e['poly_ab'])
    d = (p - cs) @ w
    box = (d > 0.03) & (np.linalg.norm(p - cs, axis=1) < 0.26)
    ix = np.flatnonzero(box); q = p[ix] - tg; a = q @ right; bb = q @ up
    fm = front_mask(d[ix], a, bb)
    ix, a, bb = ix[fm], a[fm], bb[fm]
    pts = shapely.points(np.c_[a, bb])
    s = shapely.distance(poly.boundary, pts) * np.where(shapely.contains_xy(poly, a, bb), 1, -1)
    if CFG['eyes'][side].get('clip_sphere'):      # keep the hole inside the silhouette of the old sculpted eyeball so the rim hugs the new sphere
        cq, rq, _ = fit_sphere(p[ix[s > 0]]); ca, cb = (cq - tg) @ right, (cq - tg) @ up
        poly = poly.intersection(shapely.Point(ca, cb).buffer(rq * CFG['eyes'][side]['clip_sphere'], 64))
        s = shapely.distance(poly.boundary, pts) * np.where(shapely.contains_xy(poly, a, bb), 1, -1)
    up_ = s > phi[ix]; phi[ix[up_]] = s[up_]; pid[ix[up_]] = ri
    print(side, 'inside verts', int((s > 0).sum()))

# ---------------- mouth slit (closed mouth, lip line)
# the whole sculpted smile crease (02c_mouth_crease.py): band TOP above / H below the crease line
OPEN = bool(CFG['mouth'].get('open'))      # pre-built open mouth: no slit is cut, the sculpted opening stays as it is
if not OPEN:
    MCv = np.load(WORK / 'mouth_curve.npz'); xs, YE, ZF, ZC, H, TOP = (MCv[k] for k in ('xs', 'YE', 'ZF', 'ZC', 'H', 'TOP'))
    # tube around the 3D inner lip corner: distance to a smooth curve gives clean, smooth hole edges
    from scipy.spatial import cKDTree as _KD
    xx = np.linspace(xs[0], xs[-1], 2000); curve = np.c_[xx, np.interp(xx, xs, YE), np.interp(xx, xs, ZC)]
    XCm = float(MCv['xc']); wid_ = 0.0011 + 0.0008 * np.sqrt(np.clip(1 - (xx / XCm) ** 2, 0, 1))
    DYM = CFG['mouth'].get('crease_y_center', 0.065) - 0.065
    box = (np.abs(p[:, 0]) < 0.13) & (p[:, 1] > 0.03 + DYM) & (p[:, 1] < 0.14 + DYM) & (p[:, 2] > CFG['mouth'].get('zmin', 0.74) + 0.02)
    ix = np.flatnonzero(box); q = p[ix]
    dd, ii = _KD(curve).query(q)
    s = wid_[ii] - dd
    up_ = s > phi[ix]; phi[ix[up_]] = s[up_]; pid[ix[up_]] = 2
    print('mouth inside verts', int((s > 0).sum()))

# ---------------- keep only the largest connected cut patch per region (no stray holes under the lip overhang)
kw = np.round(p * 1e6).astype(np.int64); _, w0 = np.unique(kw, axis=0, return_inverse=True); w0 = w0.ravel()
for r_ in (0, 1, 2):
    pos_ = (phi > 0) & (pid == r_)
    if not pos_.any(): continue
    pw = np.zeros(w0.max() + 1, bool); pw[w0[pos_]] = True
    fw = w0[f]; ok_ = pw[fw].all(1); ee_ = np.r_[fw[ok_][:, [0, 1]], fw[ok_][:, [1, 2]]]
    Gp = sp.coo_matrix((np.ones(len(ee_)), (ee_[:, 0], ee_[:, 1])), shape=(len(pw), len(pw)))
    _, lb_ = cg.connected_components(Gp, directed=False); cnt_ = np.bincount(lb_[pw]); big = np.argmax(cnt_ * 1)
    cnts = np.bincount(lb_, weights=pw.astype(float)); big = np.argmax(cnts)
    drop = pos_ & (lb_[w0] != big); phi[drop] = -1e-4
    print(REG[r_], 'cut patches', int((cnts > 0).sum()), 'dropped verts', int(drop.sum()))
    if r_ < 2: np.save(WORK / f'face_removed_{REG[r_]}.npy', p[(phi > 0) & (pid == r_)])   # old eyeball surface, used to fit the new eyeball

# ---------------- clip
hit = phi[f] > 0; full = hit.all(1); mixed = hit.any(1) & ~full
faces = [f[~hit.any(1)]]
ext = []; newf = []; edges = [[], [], []]; inter = {}
def X(a, c):
    k = (a, c) if a < c else (c, a)
    if k not in inter:
        a_, c_ = k; t = phi[a_] / (phi[a_] - phi[c_]); row = attrs[a_] + t * (attrs[c_] - attrs[a_])
        row[3:6] /= np.linalg.norm(row[3:6]) + 1e-12; inter[k] = len(p) + len(ext); ext.append(row)
    return inter[k]
for face in f[mixed]:
    a = int(face[-1]); keep = []; cr = []
    for c in map(int, face):
        if (phi[a] > 0) != (phi[c] > 0):
            j = X(a, c); keep.append(j); cr.append(j if phi[a] <= 0 else -1 - j)   # j >= 0: kept -> removed, else removed -> kept
        if phi[c] <= 0: keep.append(c)
        a = c
    for i in range(1, len(keep) - 1): newf.append((keep[0], keep[i], keep[i + 1]))
    pos = face[phi[face] > 0]; edges[pid[pos[0]]].append(sorted(cr, key=lambda v: v < 0) if len(cr) == 2 else cr)
    if len(cr) == 2: edges[pid[pos[0]]][-1] = [v if v >= 0 else -1 - v for v in edges[pid[pos[0]]][-1]]
faces.append(np.asarray(newf, np.int64).reshape(-1, 3)); F2 = np.concatenate(faces).astype(np.int64)
A2 = np.concatenate([attrs, np.asarray(ext)])
print('removed', int(full.sum()), 'clipped', int(mixed.sum()), 'tris now', len(F2), f'{time.time()-t0:.0f}s')

# Keep every original component, including detached scales outside the cuts.
key = np.round(A2[:, :3] * 1e6).astype(np.int64)
_, wid = np.unique(key, axis=0, return_inverse=True)
wid = wid.ravel()
NV = wid.max() + 1
small = np.zeros(0, bool)
# ---------------- rim loops
loops = {}
for i, ee in enumerate(edges):
    pts = {}; links = defaultdict(set)
    for j, k in ee:
        v1, v2 = [tuple(np.round(A2[v, :3] * 1e6).astype(np.int64)) for v in (j, k)]
        if v1 != v2:
            pts[v1] = A2[j, :3]; pts[v2] = A2[k, :3]; links[v1].add(v2); links[v2].add(v1)
    unused = set(links); found = []
    while unused:
        r0 = next(iter(unused)); comp = {r0}; st = [r0]; unused.remove(r0)
        while st:
            for k in links[st.pop()] & unused: unused.remove(k); comp.add(k); st.append(k)
        if len(comp) < 8: continue
        start = min(comp, key=lambda v: len(links[v])); loop = [start]; used = {start}; cur = start
        while (opts := links[cur] - used):
            cur = min(opts, key=lambda v: np.linalg.norm(np.subtract(v, cur))); used.add(cur); loop.append(cur)
        found.append(np.array([pts[v] for v in loop]))
    found.sort(key=len, reverse=True)
    for j, ar in enumerate(found): loops[f'{REG[i]}_{j}'] = ar
    print(REG[i], 'loops', [len(x) for x in found], 'closure gap mm', [round(float(np.linalg.norm(x[0] - x[-1])) * 1000, 2) for x in found])
# rebuild the rims from the boundary edges of the final mesh (exact, closed; the crossing-edge walk above can fragment)
Fw = wid[F2]; e = np.sort(np.r_[Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]], 1)
ue, ec = np.unique(e, axis=0, return_counts=True); be = ue[ec == 1]
WP = np.zeros((NV, 3)); WP[wid] = A2[:, :3]
# directed boundary edges (face winding) -> one Euler circuit per component: a pinch vertex (two lobes touching) no longer splits or breaks the rim
bl = []; bl_reg = []
for ri_, ee in enumerate(edges):      # clip segments are wound consistently (face order); welded ids join the seams; natural open edges of the source are not involved
    out_ = defaultdict(list)
    for j, k in ee:
        if wid[j] != wid[k]: out_[int(wid[j])].append(int(wid[k]))
    while out_:
        s0 = next(iter(out_)); stack = [s0]; circ = []
        while stack:
            v = stack[-1]
            if out_.get(v): stack.append(out_[v].pop())
            else: circ.append(stack.pop())
            if v in out_ and not out_[v]: del out_[v]
        circ = circ[::-1][:-1]
        if len(circ) >= 8: bl.append(WP[circ]); bl_reg.append(REG[ri_])
for L_ in bl: print('bloop', len(L_), L_.mean(0).round(3), (np.ptp(L_, 0) * 1000).round(1))
loops2 = defaultdict(list)
for L_, reg in zip(bl, bl_reg): loops2[reg].append(L_)
loops = {}
for reg, ls in loops2.items():
    ls.sort(key=len, reverse=True)
    for j, ar in enumerate(ls): loops[f'{reg}_{j}'] = ar
    print('boundary', reg, [len(x) for x in ls])
np.savez(WORK / 'face_rims.npz', **loops)

# ---------------- write: same material, same image bytes, new geometry
used = np.flatnonzero(np.bincount(F2.ravel(), minlength=len(A2))); remap = np.zeros(len(A2), np.int64); remap[used] = np.arange(len(used))
A3 = A2[used]; F3 = remap[F2].astype(np.uint32)
pr = g['meshes'][0]['primitives'][0]; at = pr['attributes']
imgviews = [g['images'][i]['bufferView'] for i in range(len(g['images']))]
data = bytearray(); views = []; accs = []
g2 = json.loads(json.dumps(g)); g2['bufferViews'] = []; g2['accessors'] = []
for im, vi in zip(g2['images'], imgviews):
    v = g['bufferViews'][vi]; raw = b[v.get('byteOffset', 0): v.get('byteOffset', 0) + v['byteLength']]
    im['bufferView'] = add_view(g2, data, np.frombuffer(raw, np.uint8))
P = A3[:, :3].astype(np.float32); N = A3[:, 3:6].astype(np.float32); UV = A3[:, 6:8].astype(np.float32)
at2 = {'POSITION': add_acc(g2, data, P, 5126, 'VEC3', True), 'NORMAL': add_acc(g2, data, N, 5126, 'VEC3'),
       'TEXCOORD_0': add_acc(g2, data, UV, 5126, 'VEC2')}
ind = add_acc(g2, data, F3.ravel(), 5125, 'SCALAR', target=34963)
g2['meshes'][0]['primitives'][0]['attributes'] = at2; g2['meshes'][0]['primitives'][0]['indices'] = ind
g2['meshes'][0]['name'] = f'{NAME}_Body'; g2['nodes'][0]['name'] = f'{NAME}_Body'; g2['nodes'][0].pop('matrix', None)
g2['materials'][0]['name'] = f'M_{NAME}_Body'
write(WORK / 'body_cut.glb', g2, data)
import hashlib
sha = lambda bb_: hashlib.sha1(bb_).hexdigest()
src_img = [sha(b[g['bufferViews'][v]['byteOffset']:g['bufferViews'][v]['byteOffset'] + g['bufferViews'][v]['byteLength']]) for v in imgviews]
g3, b3 = read(WORK / 'body_cut.glb')
out_img = [sha(b3[g3['bufferViews'][im['bufferView']]['byteOffset']:g3['bufferViews'][im['bufferView']]['byteOffset'] + g3['bufferViews'][im['bufferView']]['byteLength']]) for im in g3['images']]
rep = dict(input_tris=int(len(f)), removed_tris=int(full.sum()), clipped_tris=int(mixed.sum()), dropped_island_tris=int(small.sum()),
           output_tris=int(len(F3)), untouched_tris=int((~hit.any(1)).sum()), images_identical=src_img == out_img,
           rims={k: len(v) for k, v in loops.items()})
jdump(rep, QA / 'face_cut.json'); print(rep, f'{time.time()-t0:.0f}s')
