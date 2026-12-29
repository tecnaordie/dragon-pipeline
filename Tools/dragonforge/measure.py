"""dragonforge S1 ingest + S2 measure: pure numpy/scipy, no Blender.

Ingest welds the hero mesh by position and writes npy dumps. Measure works in a CANONICAL frame
(Y up, +Z forward = head, +X = dragon's left, feet on y=0, x centred, z centred on the bbox) and records the
4x4 `to_canonical` matrix so later stages can map landmarks back to GLB space.
"""
import json, os
import numpy as np
from scipy import ndimage
import scipy.sparse as sp
import scipy.sparse.csgraph as cg
import glb

AX = {'X': 0, 'Y': 1, 'Z': 2}


# ----------------------------------------------------------------------------- overlay rendering
def render_view(Q, ha, va, path, marks=(), lines=(), size=1100, hl=None, title='', bounds=None):
    """Orthographic density scatter of points Q (N,3): horizontal axis ha, vertical axis va (0=x,1=y,2=z).
    hl: optional bool mask, those points are drawn blue. marks [(xyz, rgb, radius_px, label)],
    lines [(Nx3, rgb)]. Saves a PNG."""
    from PIL import Image, ImageDraw
    h, v = Q[:, ha], Q[:, va]
    lo = np.array([h.min(), v.min()]) if bounds is None else np.array(bounds[0]); hi = np.array([h.max(), v.max()]) if bounds is None else np.array(bounds[1])
    pad = 0.04 * (hi - lo).max(); lo = lo - pad; hi = hi + pad
    s = (size - 1) / (hi - lo).max(); W = int((hi[0] - lo[0]) * s) + 1; H = int((hi[1] - lo[1]) * s) + 1
    px = ((h - lo[0]) * s).astype(np.int32); py = ((hi[1] - v) * s).astype(np.int32)
    ok = (px >= 0) & (px < W) & (py >= 0) & (py < H)
    def dens(sel):
        return np.bincount(py[sel] * W + px[sel], minlength=W * H).reshape(H, W).astype(np.float32)
    cnt = dens(ok if hl is None else ok & ~hl); g = np.clip(np.log1p(cnt) * 60, 0, 215)
    rgb = np.stack([255 - g, 255 - g, 255 - g], -1)
    if hl is not None:
        c2 = dens(ok & hl); g2 = np.clip(np.log1p(c2) * 60, 0, 215)
        blue = np.stack([255 - g2, 255 - g2 * .6, np.full_like(g2, 255)], -1)
        rgb = np.where((c2 > 0)[..., None], blue, rgb)
    im = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), 'RGB'); d = ImageDraw.Draw(im)
    P = lambda p: ((p[ha] - lo[0]) * s, (hi[1] - p[va]) * s)
    for pts, col in lines:
        d.line([P(p) for p in pts], fill=tuple(col), width=2)
    for m in marks:
        p, col, r = m[:3]; x, y = P(p); d.ellipse([x - r, y - r, x + r, y + r], outline=tuple(col), width=2)
        if len(m) > 3: d.text((x + r + 2, y - 5), m[3], fill=tuple(col))
    if title: d.text((8, 8), title, fill=(0, 0, 0))
    im.save(path)


def views(Q, outdir, prefix, marks=(), lines=(), hl=None):
    """front (x horiz), side (z horiz = forward, y up), top (x horiz, z up = forward)."""
    b = (Q.min(0), Q.max(0))
    for name, ha, va, t in (('front', 0, 1, 'front (x horiz, y up)'), ('side', 2, 1, 'side (z horiz = forward, y up)'),
                            ('top', 0, 2, 'top (x horiz, z up = forward)')):
        render_view(Q, ha, va, os.path.join(outdir, f'{prefix}_{name}.png'), marks, lines, hl=hl, title=t,
                    bounds=([b[0][ha], b[0][va]], [b[1][ha], b[1][va]]))


# ----------------------------------------------------------------------------- measure helpers
def canonical(Q, forward):
    """Rotate/shift so +Y up, +Z forward (head), +X left; feet at y=0, x and z centred on the bbox.
    -> (C float32, M 4x4 with C = M @ [Q,1])."""
    sign, ax = (1 if forward[0] == '+' else -1), forward[1]
    R = {('Z', 1): np.eye(3), ('Z', -1): np.diag([-1., 1, -1]),
         ('X', 1): np.array([[0., 0, -1], [0, 1, 0], [1, 0, 0]]), ('X', -1): np.array([[0., 0, 1], [0, 1, 0], [-1, 0, 0]])}[(ax, sign)]
    C = Q.astype(np.float64) @ R.T
    lo, hi = C.min(0), C.max(0); t = np.array([-(lo[0] + hi[0]) / 2, -lo[1], -(lo[2] + hi[2]) / 2])
    M = np.eye(4); M[:3, :3] = R; M[:3, 3] = t
    return (C + t).astype(np.float32), M


def uedges(Fw, NV):
    e = np.concatenate([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]]).astype(np.int64)
    e = e[e[:, 0] != e[:, 1]]; e.sort(1)
    k = np.unique(e[:, 0] * NV + e[:, 1])
    return np.stack([k // NV, k % NV], 1)


def flood(E, mask, seed, NV):
    """connected component (over edges with both ends in mask) containing vertex seed -> bool mask."""
    s = mask[E[:, 0]] & mask[E[:, 1]]; e = E[s]
    G = sp.coo_matrix((np.ones(len(e), np.int8), (e[:, 0], e[:, 1])), shape=(NV, NV))
    _, lab = cg.connected_components(G, directed=False)
    return (lab == lab[seed]) & mask


def resample(pts, n):
    pts = np.asarray(pts, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    t = np.linspace(0, d[-1], n)
    return np.stack([np.interp(t, d, pts[:, i]) for i in range(pts.shape[1])], 1)


def side_path(C, mask, res, start_z_end=0):
    """Centre line of the (filled) side silhouette from tail tip to snout tip via a ridge-following shortest path
    on the distance transform. -> (pts (n,3) with x=0, radius (n,)) in metres."""
    P = C[mask]; zmin, zmax = P[:, 2].min(), P[:, 2].max()
    nz = int((zmax - zmin) / res) + 3; ny = int(P[:, 1].max() / res) + 3
    iz = ((P[:, 2] - zmin) / res).astype(int) + 1; iy = (P[:, 1] / res).astype(int) + 1
    S = np.zeros((ny, nz), bool); S[iy, iz] = True
    S = ndimage.binary_closing(S, iterations=3); S = ndimage.binary_fill_holes(S)
    dt = ndimage.distance_transform_edt(S)
    idx = -np.ones(S.shape, np.int64); ys, xs = np.nonzero(S); idx[ys, xs] = np.arange(len(ys))
    cost = 1.0 / (dt + 0.5) ** 3
    rows, cols, w = [], [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        y2, x2 = ys + dy, xs + dx; ok = (y2 >= 0) & (y2 < ny) & (x2 >= 0) & (x2 < nz)
        j = np.full(len(ys), -1); j[ok] = idx[y2[ok], x2[ok]]; ok = j >= 0
        a = np.arange(len(ys))[ok]; b = j[ok]; ln = np.hypot(dy, dx)
        rows.append(a); cols.append(b); w.append(ln * (cost[ys[a], xs[a]] + cost[ys[b], xs[b]]) / 2)
    G = sp.coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(len(ys),) * 2).tocsr()
    def tip(col):
        c = np.flatnonzero(xs == col); return c[np.argmax(dt[ys[c], xs[c]])]
    a, b = tip(xs.min()), tip(xs.max())
    _, pred = cg.dijkstra(G, directed=False, indices=a, return_predecessors=True)
    path = [b]
    while path[-1] != a:
        path.append(pred[path[-1]])
        if path[-1] < 0: raise RuntimeError('no side path tail->snout')
    path = np.array(path[::-1]); py, px = ys[path], xs[path]
    z = zmin + (px - 1) * res; y = (py - 1) * res; r = dt[py, px] * res
    k = 7; ker = np.ones(k) / k
    sm = lambda v: np.r_[v[:k // 2], np.convolve(v, ker, 'valid'), v[-(k // 2):]]
    pts = np.stack([np.zeros(len(z)), sm(y), sm(z)], 1)
    return pts, sm(r)


def surface_points(C, F, v):
    """Vertices plus barycentric samples on every triangle whose longest edge exceeds 0.8 v (so the voxel shell is sealed)."""
    a, b, c = C[F[:, 0]], C[F[:, 1]], C[F[:, 2]]
    me = np.maximum(np.maximum(np.linalg.norm(a - b, axis=1), np.linalg.norm(b - c, axis=1)), np.linalg.norm(c - a, axis=1))
    nn = np.ceil(me / (0.8 * v)).astype(int)
    out = [C]
    for n in np.unique(nn[nn > 1]):
        s = nn == n; i = np.arange(n + 1); U, V = np.meshgrid(i, i); k = (U + V) <= n
        u = U[k] / n; w = V[k] / n
        out.append((a[s][:, None] * (1 - u - w)[None, :, None] + b[s][:, None] * u[None, :, None] + c[s][:, None] * w[None, :, None]).reshape(-1, 3))
    return np.concatenate(out)


_OFF = np.array([o for o in np.ndindex(3, 3, 3) if o > (1, 1, 1)]) - 1       # 13 half-neighbourhood offsets


def voxel_graph(vox, dtv):
    """26-connected graphs over voxel coords vox (N,3): (length graph, ridge-cost graph preferring thick bone centres)."""
    dim = vox.max(0) + 3; key = lambda a: (a[..., 0] * dim[1] + a[..., 1]) * dim[2] + a[..., 2]
    k0 = key(vox + 1); o = np.argsort(k0); ks = k0[o]; r, c, wl, wc = [], [], [], []
    for off in _OFF:
        kk = key(vox + 1 + off); pos = np.searchsorted(ks, kk); pos[pos == len(ks)] = 0
        ok = ks[pos] == kk; a = np.flatnonzero(ok); b = o[pos[ok]]; ln = float(np.linalg.norm(off))
        r.append(a); c.append(b); wl.append(np.full(len(a), ln)); wc.append(ln / ((dtv[a] + dtv[b]) / 2) ** 3)
    r, c = np.concatenate(r), np.concatenate(c); N = len(vox)
    mk = lambda w: sp.coo_matrix((np.concatenate(w), (r, c)), shape=(N, N)).tocsr()
    return mk(wl), mk(wc)


def trace_skeleton(Gl, Gc, root, vsize, min_branch):
    """Iterative farthest-point skeleton on the bone graph. -> (primary path root->farthest tip, [branch paths attach->tip]).
    Distances use the length graph, the paths follow the ridge-cost graph."""
    def path(src, dst):
        _, pred, srcs = cg.dijkstra(Gc, directed=False, indices=src, return_predecessors=True, min_only=True)
        p_ = [dst]
        while srcs[p_[-1]] != p_[-1] and pred[p_[-1]] >= 0 and len(p_) < 100000: p_.append(pred[p_[-1]])
        return np.array(p_[::-1])
    d0 = cg.dijkstra(Gl, directed=False, indices=root)
    fin = np.isfinite(d0); tip = int(np.argmax(np.where(fin, d0, -1)))
    primary = path([root], tip); used = set(primary.tolist()); branches = []
    while len(branches) < 12:
        d, _, _ = cg.dijkstra(Gl, directed=False, indices=np.array(sorted(used)), return_predecessors=True, min_only=True)
        d = np.where(np.isfinite(d), d, -1); far = int(np.argmax(d))
        if d[far] * vsize < min_branch: break
        b = path(sorted(used), far); branches.append(b); used.update(b.tolist())
    return primary, branches


def smooth_poly(P, k=5):
    if len(P) < k + 2: return P
    pad = k // 2; Z = np.concatenate([np.repeat(P[:1], pad, 0), P, np.repeat(P[-1:], pad, 0)])
    return np.stack([np.convolve(Z[:, i], np.ones(k) / k, 'valid') for i in range(3)], 1)


def polar_tips(Wv, wrist, L, p):
    """Finger tips of a membrane wing: maxima of the silhouette radius around the wrist, measured in the best-fit plane of
    the wing vertices (2 degree bins, circular, prominence >= wing_tip_prom_frac * rmax). -> (K,3) vertices."""
    A = Wv - wrist; Ac = A - A.mean(0); e1, e2 = np.linalg.svd(Ac[::max(1, len(Ac) // 60000)], full_matrices=False)[2][:2]
    a, b = A @ e1, A @ e2; r = np.hypot(a, b); nb = 180
    bi = (((np.arctan2(b, a) + np.pi) / (2 * np.pi)) * nb).astype(int) % nb
    o = np.lexsort((r, bi)); last = np.r_[bi[o][1:] != bi[o][:-1], True]; best = o[last]     # farthest vertex per bin
    prof = np.zeros(nb); prof[bi[best]] = r[best]
    pr = np.convolve(np.tile(prof, 3), np.ones(3) / 3, 'same')
    from scipy.signal import find_peaks
    pk, _ = find_peaks(pr, height=p['wing_tip_min_r_frac'] * prof.max(), prominence=p['wing_tip_prom_frac'] * prof.max())
    pk = pk[(pk >= nb) & (pk < 2 * nb)] - nb
    vert = {int(bi[i]): int(i) for i in best}; out = []
    for k in pk:   # refine: mean of the vertices within 0.03 L of the peak vertex that are within 0.01 L of its radius
        if k not in vert: continue
        i = vert[k]; sel = (np.linalg.norm(Wv - Wv[i], axis=1) < 0.03 * L) & (r > r[i] - 0.01 * L)
        out.append(Wv[sel].mean(0))
    return np.array(out).reshape(-1, 3)


def guided_wing(guides, dt, lo, voxel):
    """Lift front-view rib guides into the solid using voxel thickness and depth continuity."""
    from scipy.interpolate import PchipInterpolator

    def lift(points, start_depth=None):
        control = (np.asarray(points) - lo[:2]) / voxel - 0.5
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(control, axis=0), axis=1))]
        xy = PchipInterpolator(arc, control)(np.linspace(0, arc[-1], int(np.ceil(arc[-1])) + 1))
        ij = np.clip(np.rint(xy).astype(int), 1, np.array(dt.shape[:2]) - 2)
        depth = np.arange(dt.shape[2])
        transitions = 0.20 * np.abs(depth[:, None] - depth)
        back = []
        score = np.zeros(len(depth)) if start_depth is None else -transitions[start_depth]
        for x, y in ij:
            thickness = dt[x - 1:x + 2, y - 1:y + 2].max(axis=(0, 1))
            previous = score[:, None] - transitions
            source = previous.argmax(axis=0)
            score = previous[source, depth] + np.log1p(thickness) - (thickness == 0) * 2
            back.append(source)
        z = [int(score.argmax())]
        for source in reversed(back[1:]):
            z.append(source[z[-1]])
        z = np.array(z[::-1])
        offsets = np.array(list(np.ndindex(3, 3))) - 1
        candidates = ij[:, None] + offsets
        thickness = dt[candidates[..., 0], candidates[..., 1], z[:, None]]
        distance2 = np.sum((candidates - xy[:, None]) ** 2, axis=2)
        best = (thickness - 0.65 * distance2).argmax(axis=1)
        ridge_xy = candidates[np.arange(len(xy)), best]
        on_mesh = thickness[np.arange(len(xy)), best] > 0
        xy[on_mesh] = (xy[on_mesh] + ridge_xy[on_mesh]) / 2
        line = lo + (np.column_stack([xy, z]) + 0.5) * voxel
        smoothed = smooth_poly(line)
        smoothed[[0, -1]] = line[[0, -1]]
        return smoothed

    arm = lift(guides['arm'][::-1])[::-1].copy()
    wrist = arm[-1]
    wrist_depth = int(round((wrist[2] - lo[2]) / voxel - 0.5))
    fingers = []
    for points in guides['fingers']:
        line = lift([guides['arm'][-1], *points], wrist_depth)
        line[0] = wrist
        fingers.append(line)
    return arm, wrist, fingers


def detect_wings(C, Fw, L, H, p):
    """Wing region + chains, membrane independent (wings may be missing: only arm struts).
    1. voxelise the welded mesh (triangle-sampled shell, closing, fill) at L/wing_vox_div;
    2. body core = opening of the solid with radius wing_core_rho_frac*L (thinner parts: arm, fingers, membrane, spikes vanish);
       residual = solid farther than wing_band_frac*L from the core; wing = residual component holding the outermost
       vertex above wing_seed_y_frac*H on each side (the band cuts the thin skin layer, so only real appendages stay connected);
    3. bones = region voxels with distance transform >= wing_bone_dt voxels (arm + fingers; membrane is thinner);
       geodesic skeleton on the bone voxel graph (Dijkstra, iterative farthest point): primary path root->farthest tip,
       branches longer than wing_min_branch_frac*L; wrist = centroid of the branch attach points; arm = primary path up to it.
    4. membrane wing (projected area on the best-fit plane > wing_membrane_area_frac*L^2): finger tips = maxima of the
       silhouette radius around the wrist (polar_tips), kept when a bone carries the wrist->tip ridge path and the tip is
       off the cut face (rejected candidates stay in measure.json). Bare struts: skeleton branches, ends extended to the
       farthest region vertex.
    5. If a side has front-view guides, trace its arm and ribs through the original solid so the core cutoff cannot
       remove their common wrist. Keep the automatic region and expand it around the guided paths.
    -> dict(mask, present, halfspan, body_halfwidth, vox, sides{L,R: root, arm, wrist, fingers, tips, n, ...})."""
    NV = len(C); hs = float(np.abs(C[:, 0]).max()); v = L / p['wing_vox_div']
    out = dict(mask=np.zeros(NV, bool), present=False, sides={}, halfspan=hs, vox=v)
    low = np.abs(C[C[:, 1] < p['leg_band_frac'] * H, 0]); out['body_halfwidth'] = float(np.percentile(low, 99)) if len(low) else hs
    P = surface_points(C, Fw, v); lo = C.min(0) - 4 * v
    ix = np.floor((P - lo) / v).astype(np.int32); shape = tuple(ix.max(0) + 5); del P
    S = np.zeros(shape, bool); S[ix[:, 0], ix[:, 1], ix[:, 2]] = True; del ix
    S = ndimage.binary_fill_holes(ndimage.binary_closing(S, structure=np.ones((3, 3, 3))))
    dt = ndimage.distance_transform_edt(S).astype(np.float32)
    rho = p['wing_core_rho_frac'] * L / v
    core = ndimage.distance_transform_edt(~(dt > rho)) <= rho
    dcore = ndimage.distance_transform_edt(~core).astype(np.float32); del core
    resid = S & (dcore > p['wing_band_frac'] * L / v); del S
    lab, _ = ndimage.label(resid, structure=np.ones((3, 3, 3))); del resid
    cnt = np.bincount(lab.ravel()); cnt[0] = 0
    vi = np.floor((C - lo) / v).astype(np.int32); vlab = lab[vi[:, 0], vi[:, 1], vi[:, 2]]
    for name, s in (('L', 1), ('R', -1)):
        cand = np.flatnonzero((C[:, 1] > p['wing_seed_y_frac'] * H) & (vlab > 0) & (cnt[vlab] >= p['wing_min_vox']))
        if not len(cand): continue
        seed = cand[np.argmax(s * C[cand, 0])]; reg_lab = vlab[seed]
        vm = vlab == reg_lab; out['mask'] |= vm
        R = lab == reg_lab; vox = np.argwhere(R); n_reg = len(vox)
        dtv = dt[vox[:, 0], vox[:, 1], vox[:, 2]]; dcv = dcore[vox[:, 0], vox[:, 1], vox[:, 2]]
        sd = dict(n=int(vm.sum()), region_voxels=int(n_reg), tips=np.zeros((0, 3)), fingers=[], arm=np.zeros((0, 3)))
        out['sides'][name] = sd
        bone = dtv >= p['wing_bone_dt']
        if bone.sum() < 20: continue
        bv = vox[bone]; bdt = dtv[bone]; bdc = dcv[bone]
        # bones that are cut off from the main bone component are ignored (arm tapering below the threshold)
        Gl, Gc = voxel_graph(bv, bdt)
        cut = np.flatnonzero(bdc <= bdc.min() + 2)     # root = bone voxel nearest the centre of the cut disc (stable L/R)
        root = int(cut[np.argmin(np.linalg.norm(bv[cut] - bv[cut].mean(0), axis=1))])
        ncomp, cl = cg.connected_components(Gl, directed=False)
        keep = np.flatnonzero(cl == cl[root]); remap = -np.ones(len(bv), int); remap[keep] = np.arange(len(keep))
        if len(keep) < len(bv):
            bv, bdt, bdc = bv[keep], bdt[keep], bdc[keep]; Gl, Gc = voxel_graph(bv, bdt); root = int(remap[root])
        to_w = lambda a: lo + (np.asarray(a, float) + 0.5) * v
        prim, brs = trace_skeleton(Gl, Gc, root, v, p['wing_min_branch_frac'] * L)
        W = to_w(bv); prim_pts = smooth_poly(W[prim]); br_pts = [smooth_poly(W[b]) for b in brs]
        # wrist = centroid of the branch attach points; arm = primary path up to the node nearest to it
        if br_pts:
            attach = np.array([b[0] for b in br_pts]); wrist = attach.mean(0)
            kw = int(np.argmin(np.linalg.norm(prim_pts - wrist, axis=1))); wrist = prim_pts[kw]
            keep_b = [b for b in br_pts if np.linalg.norm(b[0] - wrist) < p['wing_branch_wrist_frac'] * L]
            arm = prim_pts[:kw + 1]; fing = [prim_pts[kw:]] + [np.vstack([wrist, b]) for b in keep_b]
        else: wrist = None; arm = prim_pts; fing = []
        Wv = C[vm]; Rw = lo + (vox + 0.5) * v
        # membrane present: projected area of the region on its best-fit plane (a bare arm tube stays far below a membrane)
        Rc = Rw - Rw.mean(0); e1, e2 = np.linalg.svd(Rc[::max(1, len(Rc) // 40000)], full_matrices=False)[2][:2]
        cells = np.unique(np.floor(np.stack([Rc @ e1, Rc @ e2], 1) / v).astype(np.int64), axis=0)
        sd['projected_area_L2'] = float(len(cells) * v * v / L ** 2); sd['membrane'] = bool(sd['projected_area_L2'] > p['wing_membrane_area_frac'])
        if sd['membrane'] and wrist is not None:
            # tips = maxima of the silhouette radius around the wrist (membrane scallops); fingers = ridge-cost paths wrist -> tip
            tips = polar_tips(Wv, wrist, L, p)
            _, Gcr = voxel_graph(vox, dtv); nw = int(np.argmin(np.linalg.norm(Rw - wrist, axis=1)))
            _, pred = cg.dijkstra(Gcr, directed=False, indices=nw, return_predecessors=True); fing = []
            cand = []
            for t_ in tips:   # a tip is a finger when a bone (dt >= wing_bone_dt) carries most of the path and it is not on the cut face
                pth = [int(np.argmin(np.linalg.norm(Rw - t_, axis=1)))]
                while pth[-1] != nw and pred[pth[-1]] >= 0: pth.append(int(pred[pth[-1]]))
                bf = float((dtv[pth] >= p['wing_bone_dt']).mean()); dcv_t = float(dcv[pth[0]])
                ok_ = bf >= p['wing_finger_bone_frac'] and dcv_t > p['wing_band_frac'] * L / v + p['wing_cut_margin_vox']
                cand.append(dict(tip=np.round(t_, 4).tolist(), bone_frac=round(bf, 2), dcore_vox=round(dcv_t, 1), finger=bool(ok_)))
                if ok_: fing.append(np.vstack([wrist, smooth_poly(Rw[pth[::-1]]), t_]))
            sd['tip_candidates'] = cand
        elif fing:   # bare struts: extend every chain end to the farthest region vertex in its direction (bones taper)
            ext = []
            for f in fing:
                e = f[-1]; dvec = e - f[max(0, len(f) - 9)]; dvec /= np.linalg.norm(dvec) + 1e-12
                dd = Wv - e; dl = np.linalg.norm(dd, axis=1) + 1e-12; ok = (dl < p['wing_tip_ext_frac'] * L) & ((dd @ dvec) / dl > 0.6)
                if ok.any():
                    pr = (dd[ok] @ dvec); e2_ = Wv[ok][pr >= np.percentile(pr, 98)].mean(0); f = np.vstack([f, e2_])
                ext.append(f)
            fing = ext
        if fing:   # order leading edge first: polar angle of the tip around the wrist in the front plane (x outward, y up)
            ang = [np.arctan2(f[-1][1] - wrist[1], s * (f[-1][0] - wrist[0])) for f in fing]
            fing = [fing[i] for i in np.argsort(-np.array(ang))]
        # root: arm start pushed inward along the arm direction by the band width (shoulder lies inside the core)
        a0 = arm[0]; da = a0 - arm[min(len(arm) - 1, 8)]; da /= np.linalg.norm(da) + 1e-12
        root_pt = a0 + da * (p['wing_band_frac'] * L)
        guides = p.get('wing_guides', {}).get(name)
        if guides:
            arm, wrist, fing = guided_wing(guides, dt, lo, v)
            root_pt = arm[0]
        sd.update(root=root_pt, wrist=wrist if wrist is not None else arm[-1], arm=arm, fingers=fing,
                  tips=np.array([f[-1] for f in fing]) if fing else arm[-1:], n_branches=len(br_pts), branches=br_pts, prim=prim_pts)
        # Limit the bone dilation to the wing's voxel box. Its radius matches the old EDT threshold.
        if guides:
            path_voxels = np.floor((np.vstack([arm, *fing]) - lo) / v).astype(int)
            bv = np.vstack([bv, path_voxels])
        radius = p['wing_bone_dt'] + 0.8
        margin = int(np.ceil(radius))
        ball = np.sum(np.mgrid[-margin:margin + 1, -margin:margin + 1, -margin:margin + 1] ** 2, axis=0) <= radius ** 2
        lower = bv.min(0) - margin
        bonecore = np.zeros(bv.max(0) - lower + margin + 1, bool)
        bonecore[tuple((bv - lower).T)] = True
        near_bone = ndimage.binary_dilation(bonecore, structure=ball)
        local = vi - lower
        in_box = ((local >= 0) & (local < near_bone.shape)).all(axis=1)
        on_bone = np.zeros(NV, bool)
        on_bone[in_box] = near_bone[tuple(local[in_box].T)]
        if guides:
            vm |= on_bone & (s * C[:, 0] > 0)
            out['mask'] |= vm
            sd['n'] = int(vm.sum())
        sd['membrane_mask'] = vm & ~on_bone
        sd['bone_voxels'] = int(len(bdt))
        out['present'] = True
    out['present'] = bool(out['sides']) and all('root' in s for s in out['sides'].values())
    return out


def detect_legs(C, nonwing, p):
    """Leg axis points from y slices: 4 largest occupancy blobs per slice (front/hind x left/right).
    -> dict name -> (K,3) axis points bottom->top, plus foot centre."""
    H = float(C[:, 1].max()); L = float(np.ptp(C[:, 2])); cell = L / p['leg_cell_div']
    X, Y, Z = C[:, 0], C[:, 1], C[:, 2]
    zlo, zhi = Z.min(), Z.max(); xhi = np.abs(X).max()
    nx = int(2 * xhi / cell) + 3; nz = int((zhi - zlo) / cell) + 3
    amin = (p['leg_min_blob_frac'] * H / cell) ** 2
    tracks = {k: [] for k in ('front_L', 'front_R', 'hind_L', 'hind_R')}
    step = p['leg_slice_step_frac'] * H; win = step / 2
    first_area = {}
    zsplit = None
    for y0 in np.arange(0.015 * H, p['leg_max_y_frac'] * H, step):
        sel = nonwing & (np.abs(Y - y0) < win)
        if sel.sum() < 50: continue
        ix = ((X[sel] + xhi) / cell).astype(int) + 1; iz = ((Z[sel] - zlo) / cell).astype(int) + 1
        S = np.zeros((nx, nz), bool); S[ix, iz] = True
        S = ndimage.binary_closing(S, iterations=2); S = ndimage.binary_fill_holes(S)
        lab, n = ndimage.label(S)
        if n < 4:
            if tracks['front_L']: break
            continue
        area = ndimage.sum(S, lab, range(1, n + 1)); cm = np.array(ndimage.center_of_mass(S, lab, range(1, n + 1)))
        big = np.argsort(-area)[:4]
        if (area[big] < amin).any(): continue
        cx = cm[big, 0] * cell - xhi - cell; cz = cm[big, 1] * cell + zlo - cell; ar = area[big]
        left = cx > 0
        if left.sum() != 2: continue
        zs = np.median(cz) if zsplit is None else zsplit
        fr = cz > zs
        if not ((left & fr).sum() == 1 and (left & ~fr).sum() == 1 and (~left & fr).sum() == 1 and (~left & ~fr).sum() == 1): continue
        if zsplit is None: zsplit = zs
        for i in range(4):
            key = ('front' if fr[i] else 'hind') + ('_L' if left[i] else '_R')
            if key not in first_area: first_area[key] = ar[i]
            if ar[i] > p['leg_merge_ratio'] * first_area[key]: continue
            tracks[key].append([cx[i], y0, cz[i]])
    return {k: np.array(v) for k, v in tracks.items()}


# ----------------------------------------------------------------------------- ingest
def weld(P, tol=1e-6):
    """Weld by quantised position. -> (wid uint32 per vertex, Q float32 welded positions)."""
    k = np.round(P.astype(np.float64) / tol).astype(np.int64)
    o = np.lexsort((k[:, 2], k[:, 1], k[:, 0])); ks = k[o]
    first = np.r_[True, (ks[1:] != ks[:-1]).any(1)]
    ids = np.cumsum(first) - 1
    wid = np.empty(len(P), np.uint32); wid[o] = ids
    Q = np.empty((int(ids[-1]) + 1, 3), np.float32); Q[ids] = P[o]
    return wid, Q


def edge_stats(Fw, NV):
    """edge multiplicity: boundary (1 tri), manifold (2), non-manifold (>2); component labels."""
    e = np.concatenate([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]]).astype(np.int64)
    e = e[e[:, 0] != e[:, 1]]; e.sort(1)
    key = e[:, 0] * NV + e[:, 1]
    uk, cnt = np.unique(key, return_counts=True)
    ue = np.stack([uk // NV, uk % NV], 1)
    G = sp.coo_matrix((np.ones(len(ue), np.int8), (ue[:, 0], ue[:, 1])), shape=(NV, NV))
    ncomp, lab = cg.connected_components(G, directed=False)
    return dict(edges=len(uk), boundary=int((cnt == 1).sum()), nonmanifold=int((cnt > 2).sum())), ncomp, lab


def guess_forward(Q):
    """Head end guess: the horizontal end whose outer band has the higher 90th percentile height
    (raised head/neck vs tail lying low), tried on the longer horizontal extent. Returns '+Z', '-X', ..."""
    ext = np.ptp(Q, 0); best = None
    y0 = Q[:, 1].min(); h = np.ptp(Q[:, 1])
    for a, name in ((0, 'X'), (2, 'Z')):
        lo, hi = Q[:, a].min(), Q[:, a].max(); w = (hi - lo) * 0.12
        top = np.percentile(Q[Q[:, a] > hi - w, 1], 90); bot = np.percentile(Q[Q[:, a] < lo + w, 1], 90)
        score = abs(top - bot) / h
        if best is None or score > best[0]: best = (score, ('+' if top > bot else '-') + name)
    return best[1], float(best[0])


def ingest(hero, outdir, params):
    os.makedirs(outdir, exist_ok=True)
    J, buf = glb.read_glb(hero)
    m = glb.mesh_arrays(J, buf)
    P, F, UV = m['P'], m['F'], m['UV']
    wid, Q = weld(P)
    Fw = wid[F]
    nondeg = (Fw[:, 0] != Fw[:, 1]) & (Fw[:, 1] != Fw[:, 2]) & (Fw[:, 0] != Fw[:, 2])
    es, ncomp, lab = edge_stats(Fw[nondeg], len(Q))
    csize = np.bincount(lab); dom = int(csize.argmax())
    used = np.zeros(len(Q), bool); used[Fw.ravel()] = True
    imgs = []
    for i, im in enumerate(J.get('images', [])):
        v = J['bufferViews'][im['bufferView']]
        imgs.append(dict(index=i, mime=im.get('mimeType'), bytes=v['byteLength']))
    ground = float(Q[:, 1].min())
    fwd, fscore = guess_forward(Q)
    np.save(os.path.join(outdir, 'weld_q.npy'), Q)
    np.save(os.path.join(outdir, 'faces_w.npy'), Fw[nondeg].astype(np.uint32))
    np.save(os.path.join(outdir, 'wid.npy'), wid)
    bb = [Q.min(0).tolist(), Q.max(0).tolist()]
    info = dict(
        hero=str(hero), tris=int(len(F)), tris_nondegenerate=int(nondeg.sum()), verts=int(len(P)), welded_verts=int(len(Q)),
        materials=len(J.get('materials', [])), images=imgs, has_uv=UV is not None, prims=len(m['prims']),
        bbox=bb, extent=np.ptp(Q, 0).tolist(), ground_y=ground, up_axis='+Y (glTF)',
        facing_guess=fwd, facing_score=fscore, **es, components=int(ncomp),
        dominant_component_vert_frac=float(csize[dom] / used.sum()) if used.any() else 0.0,
        boundary_edge_frac=es['boundary'] / max(es['edges'], 1), nonmanifold_edge_frac=es['nonmanifold'] / max(es['edges'], 1))
    # gate: hard failures only; open boundaries / non-manifold edges are reported, not blocking
    problems = []
    if info['tris'] == 0: problems.append('no triangles')
    if not info['has_uv']: problems.append('no UV')
    if info['dominant_component_vert_frac'] < 0.5: problems.append('no dominant body component')
    warn = []
    if info['boundary_edge_frac'] > 0.01: warn.append('open boundary edges > 1 %')
    if info['nonmanifold_edge_frac'] > 0.005: warn.append('non-manifold edges > 0.5 %')
    if ncomp > 50: warn.append(f'{ncomp} components')
    info['problems'] = problems; info['warnings'] = warn
    json.dump(info, open(os.path.join(outdir, 'ingest.json'), 'w'), indent=1)
    return info, ('fail' if problems else 'pass')


# ----------------------------------------------------------------------------- measure stage
DEFAULTS = dict(
    leg_band_frac=0.22, wing_vox_div=300, wing_core_rho_frac=0.03, wing_band_frac=0.02, wing_seed_y_frac=0.30,
    wing_min_vox=400, wing_bone_dt=2.0, wing_min_branch_frac=0.085, wing_branch_wrist_frac=0.16, wing_tip_ext_frac=0.06,
    wing_membrane_area_frac=0.02, wing_tip_prom_frac=0.03, wing_finger_bone_frac=0.85, wing_cut_margin_vox=3, wing_tip_min_r_frac=0.3, wing_fingers=4, mirror_max_frac=0.015,
    leg_cell_div=320, leg_min_blob_frac=0.04, leg_slice_step_frac=0.02, leg_max_y_frac=0.5, leg_merge_ratio=3.0,
    path_res_div=500, n_tail=14, n_trunk=4, n_neck=5, joint_lift_frac=0.10, mirror_tol_frac=0.01,
    head_len_frac=0.24, head_len_max_frac=0.34)


def _to_glb(M, pts):
    R, t = M[:3, :3], M[:3, 3]
    return (np.asarray(pts, float) - t) @ R      # inverse of C = Q R^T + t


def run_measure(w, idir, odir):
    p = {**DEFAULTS, **w.params.get('measure', {})}
    ing = json.load(open(os.path.join(idir, 'ingest.json')))
    fwd = w.params.get('axes', {}).get('forward', 'auto'); fwd = ing['facing_guess'] if fwd == 'auto' else fwd
    Q = np.load(os.path.join(idir, 'weld_q.npy')); Fw = np.load(os.path.join(idir, 'faces_w.npy')); NV = len(Q)
    C, M = canonical(Q, fwd); del Q
    L = float(np.ptp(C[:, 2])); H = float(C[:, 1].max())
    wg = detect_wings(C, Fw, L, H, p); del Fw
    nonwing = ~wg['mask']
    legs = detect_legs(C, nonwing, p)
    pts, rad = side_path(C, nonwing, L / p['path_res_div'])
    lm = {}; checks = {}; sc = dict(length=L, height=H, halfspan=wg['halfspan'], body_halfwidth=wg['body_halfwidth'], forward=fwd,
                                   wing_present=wg['present'])
    # legs: foot = mean of the lowest 3 slices, joint = line fit over the top 5 valid slices lifted by joint_lift_frac*H
    for k, a in legs.items():
        ok = len(a) >= 3; checks[f'leg_{k}'] = bool(ok)
        if not ok: continue
        lm[f'{k}_axis'] = a; lm[f'{k}_foot'] = a[:3].mean(0, keepdims=True)
        # first-pass joint: top valid slice lifted vertically (x,z kept: the leg column stays vertical inside the body)
        lm[f'{k}_joint'] = np.array([[a[-1, 0], a[-1, 1] + p['joint_lift_frac'] * H, a[-1, 2]]])
    have_legs = all(checks.get(f'leg_{k}') for k in legs)
    # spine segmentation from leg joints
    n = len(pts)
    def near(q): return int(np.argmin(np.hypot(pts[:, 1] - q[1], pts[:, 2] - q[2])))
    if have_legs:
        hind = np.mean([lm['hind_L_joint'][0], lm['hind_R_joint'][0]], 0); front = np.mean([lm['front_L_joint'][0], lm['front_R_joint'][0]], 0)
        ip, ic = near(hind), near(front)
    else: ip, ic = int(n * .35), int(n * .6)
    ic = max(ic, ip + 2)
    # head = last head_len_frac*L of the centre line before the snout tip (inscribed-radius peaks are unreliable: manes and
    # frills fill the neck/head gap). ih = neck/head junction, ihc = head centre. Override via params measure.head_len_frac.
    dsn = np.linalg.norm(pts - pts[-1], axis=1)
    def last_ge(v): j = np.flatnonzero(dsn >= v); return int(j[-1]) if len(j) else 0
    # neck/head junction: walking back from the snout, the first steep (> 50 deg) stretch of the centre line, at least
    # 0.1 L from the tip; falls back to head_len_frac*L (Euclidean) when the line never turns steeply.
    k = 15; dz = pts[k:, 2] - pts[:-k, 2]; dy = pts[k:, 1] - pts[:-k, 1]; steep = np.abs(dy) > 1.2 * np.abs(dz)
    cand = [i + k // 2 for i in range(len(steep) - 1, -1, -1) if steep[i] and dsn[i + k // 2] >= 0.1 * L and i + k // 2 > ic]
    ih = cand[0] if cand and dsn[cand[0]] <= p['head_len_max_frac'] * L else last_ge(p['head_len_frac'] * L)
    ih = max(min(ih, n - 2), ic + 1); ihc = (ih + n - 1) // 2
    lm['tail'] = resample(pts[:ip + 1], p['n_tail']); lm['trunk'] = resample(pts[ip:ic + 1], p['n_trunk'])
    lm['neck'] = resample(pts[ic:ih + 1], p['n_neck']); lm['spine_path'] = pts[::max(1, n // 120)]
    lm['pelvis'] = pts[ip:ip + 1]; lm['chest'] = pts[ic:ic + 1]
    if have_legs:   # second pass: hip/shoulder at torso centre height (mean y of the trunk centre line)
        ytr = float(pts[ip:ic + 1, 1].mean())
        for k in legs:
            if f'{k}_joint' in lm: lm[f'{k}_joint'][0, 1] = max(lm[f'{k}_joint'][0, 1], ytr)
    hc, hr = pts[ihc], float(rad[ihc]); lm['head_center'] = hc[None]; sc['head_radius'] = hr; lm['head_base'] = pts[ih:ih + 1]
    hm = nonwing & (C[:, 2] > pts[ih][2] - 0.03 * L) & (C[:, 1] > hc[1] - 1.5 * hr)
    Hd = C[hm]; sc['head_verts'] = int(hm.sum())
    lm['snout'] = Hd[Hd[:, 2] >= np.percentile(Hd[:, 2], 99.8)].mean(0, keepdims=True)
    lm['crown'] = Hd[Hd[:, 1] >= np.percentile(Hd[:, 1], 99.9)].mean(0, keepdims=True)
    lm['head_bbox'] = np.array([Hd.min(0), Hd.max(0)])
    checks['spine_path'] = bool(n > 20 and ip < ic < ih)
    checks['head'] = bool(hm.sum() > 1000)
    # wings
    sc['wing_membrane'] = bool(wg['sides']) and all(sd.get('membrane') for sd in wg['sides'].values())
    sc['finger_count'] = {k: len(sd['fingers']) for k, sd in wg['sides'].items()}
    if wg['sides'] or p.get('wing_guides'):
        for name in ('L', 'R'):
            checks[f'wing_{name}'] = False
    for name, sd in wg['sides'].items():
        if 'root' not in sd: checks[f'wing_{name}'] = False; continue
        lm[f'wing_{name}_root'] = sd['root'][None]; lm[f'wing_{name}_wrist'] = sd['wrist'][None]; lm[f'wing_{name}_tips'] = sd['tips']
        lm[f'wing_{name}_arm'] = resample(sd['arm'], 12)
        for i, f in enumerate(sd['fingers']): lm[f'wing_{name}_finger_{i + 1}'] = resample(f, 12)
        sc[f'wing_{name}_verts'] = sd['n']; sc[f'wing_{name}_projected_area_L2'] = sd['projected_area_L2']
        sc[f'wing_{name}_tip_candidates'] = sd.get('tip_candidates')
        arm_len = float(np.linalg.norm(np.diff(sd['arm'], axis=0), axis=1).sum()) if len(sd['arm']) > 1 else 0.0
        sc[f'wing_{name}_arm_length'] = arm_len
        checks[f'wing_{name}'] = bool(arm_len > 0.1 * L and (not sd['membrane'] or len(sd['fingers']) == p['wing_fingers']))
    # mirror error: left landmark vs mirrored right landmark, as fraction of body length
    errors = {}
    for a in lm:                                   # single points: feet, joints, wing root/wrist
        b = a.replace('_L_', '_R_')
        if '_L_' in a and b in lm and not a.endswith(('_axis', '_tips', '_arm')) and '_finger_' not in a:
            errors[a] = float(np.linalg.norm(lm[a][0] - lm[b][0] * [-1, 1, 1]) / L)
    if 'wing_L_tips' in lm and 'wing_R_tips' in lm:      # fingertips, leading edge first
        m = min(len(lm['wing_L_tips']), len(lm['wing_R_tips']))
        distances = np.linalg.norm(lm['wing_L_tips'][:m] - lm['wing_R_tips'][:m] * [-1, 1, 1], axis=1)
        errors.update({f'wing_L_tip_{i}': float(d / L) for i, d in enumerate(distances, 1)})
    sc['mirror_errors_frac'] = errors
    sc['mirror_error_mean_frac'] = float(np.mean(list(errors.values()))) if errors else None
    sc['mirror_error_max_frac'] = max(errors.values(), default=None)
    checks['mirror'] = bool(errors) and sc['mirror_error_mean_frac'] < p['mirror_tol_frac'] and sc['mirror_error_max_frac'] < p['mirror_max_frac']
    sc['mirror_asymmetry_reason'] = p.get('mirror_asymmetry_reason')
    # overlays
    S = max(1, len(C) // 600000)
    marks = []; lines = []
    G = (0, 160, 0); R_ = (255, 0, 0); MG = (200, 0, 200); OR = (255, 140, 0); YL = (200, 170, 0); CY = (0, 170, 200)
    for k, v in lm.items():
        if k.endswith('_axis'): lines.append((v, G))
        elif k.endswith('_foot') or k.endswith('_joint'): marks += [(q, G, 7, k.replace('_joint', 'J').replace('_foot', 'F')) for q in v]
        elif k.endswith('_root'): marks += [(q, MG, 8, k) for q in v]
        elif k.endswith('_wrist'): marks += [(q, OR, 8, 'wrist') for q in v]
        elif k.endswith('_tips'): marks += [(q, YL, 6, 'tip') for q in v]
        elif k == 'head_base': marks += [(q, CY, 6, 'head_base') for q in v]
        elif k in ('tail', 'trunk', 'neck'): lines.append((v, R_)); marks += [(q, R_, 4) for q in v]
    marks += [(hc, CY, max(6, int(hr * 1100 / max(L, H) * .5)), 'head'), (lm['snout'][0], CY, 6, 'snout')]
    views(C[::S], odir, 'overlay', marks, lines, hl=wg['mask'][::S])
    # wing close-up: front + top, one colour per chain (arm magenta, fingers 1..n red/green/blue/orange/teal/brown)
    if wg['mask'].any():
        FC = [(230, 20, 20), (0, 160, 0), (20, 60, 255), (255, 140, 0), (0, 170, 170), (130, 70, 20), (120, 0, 160)]
        wl, wm_ = [], []
        for name, sd in wg['sides'].items():
            if 'root' not in sd: continue
            wl.append((sd['arm'], (200, 0, 200)))
            wm_ += [(sd['root'], (200, 0, 200), 7, 'root'), (sd['wrist'], (0, 0, 0), 8, 'wrist')]
            for i, f in enumerate(sd['fingers']): wl.append((f, FC[i % len(FC)])); wm_.append((f[-1], FC[i % len(FC)], 7, f'f{i + 1}'))
        WV = C[wg['mask']]; b = (WV.min(0), WV.max(0)); Sw = max(1, len(WV) // 400000)
        for nm, ha, va in (('front', 0, 1), ('top', 0, 2)):
            shown = C[::S] if p.get('wing_guides') else WV[::Sw]
            bounds = None if p.get('wing_guides') else ([b[0][ha], b[0][va]], [b[1][ha], b[1][va]])
            render_view(shown, ha, va, os.path.join(odir, f'overlay_wing_{nm}.png'), wm_, wl,
                        title=f'wing {nm} membrane={sc["wing_membrane"]} fingers={sc["finger_count"]}',
                        bounds=bounds)
    # head close-up (head verts only, own bounds)
    HV = Hd[::max(1, len(Hd) // 300000)]
    render_view(HV, 2, 1, os.path.join(odir, 'overlay_head_side.png'), [(hc, CY, 6, 'head'), (lm['snout'][0], CY, 6, 'snout'), (lm['crown'][0], CY, 6, 'crown')], title='head side')
    render_view(HV, 0, 1, os.path.join(odir, 'overlay_head_front.png'), [(hc, CY, 6, 'head')], title='head front')
    doc = dict(forward=fwd, to_canonical=M.tolist(), scalars=sc, checks=checks, params_used=p,
               landmarks={k: np.round(v, 5).tolist() for k, v in lm.items()},
               landmarks_glb={k: np.round(_to_glb(M, v), 5).tolist() for k, v in lm.items()})
    json.dump(doc, open(os.path.join(odir, 'measure.json'), 'w'), indent=1)
    np.save(os.path.join(odir, 'wing_mask.npy'), np.packbits(wg['mask']))     # all wing region vertices (arm + bones + membrane)
    mm = np.zeros(len(C), bool)
    for sd in wg['sides'].values(): mm |= sd.get('membrane_mask', mm)
    np.save(os.path.join(odir, 'wing_membrane_mask.npy'), np.packbits(mm))     # region vertices that are not on a bone
    pp = w.params; pp['auto'] = dict(measure_json='10_measure/measure.json', forward=fwd, wing_present=wg['present'],
                                     mirror_error_mean_frac=sc['mirror_error_mean_frac']); w.save_params(pp)
    metrics = dict(checks=checks, **{k: sc[k] for k in ('length', 'height', 'halfspan', 'wing_present', 'mirror_error_mean_frac', 'mirror_error_max_frac', 'mirror_asymmetry_reason', 'head_radius', 'wing_membrane', 'finger_count')},
                   legs={k: len(v) for k, v in legs.items()}, spine_pts=int(n), wing_tips=sc['finger_count'])
    ok = all(passed or (check == 'mirror' and errors and sc['mirror_asymmetry_reason'])
             for check, passed in checks.items())
    return metrics, ('needs_review' if ok else 'fail')

