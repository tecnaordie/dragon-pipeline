"""Give every tooth to exactly one jaw, topologically (no colour, no per-species boxes).

The precursor weights split head/jaw with a plane along the lip line. The one long contour of that split
is lips + throat; every SMALL CLOSED contour is a tooth (or tongue tip) crossing the plane:
  tip    - one side of the contour is a small dead end: the whole tooth goes to the side it grows from
  bridge - the generated mesh fused the tooth to the opposite gum: cut at the thinnest cross-section,
           cap both ends, each half rigid on its own bone.
Cut vertices are duplicated in place, so nothing opens while the mouth is at rest.
"""
import copy
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

NUDGE = 5e-6      # metres: keeps the two copies of a seam vertex distinct for position welding


def _comp(n, a, b):
    return connected_components(coo_matrix((np.ones(len(a), 'b'), (a, b)), shape=(n, n)), directed=False)[1]


def _loops(tri, up, closed=None):
    """crossing triangles of the boolean vertex field `up`, and the contour id of each"""
    s = up[tri]
    cross = np.flatnonzero(s.any(1) & ~s.all(1))
    t = tri[cross]
    if not len(t):
        return cross, np.zeros(0, int)
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1).astype(np.int64)
    tid = np.tile(np.arange(len(t)), 3)
    x = up[e[:, 0]] != up[e[:, 1]]
    _, k = np.unique(e[x, 0]*len(up)+e[x, 1], return_inverse=True)
    lab = np.unique(_comp(len(t)+k.max()+1, tid[x], len(t)+k)[:len(t)], return_inverse=True)[1]
    if closed is not None:      # contours that end on an open mesh border are lips, not teeth
        lone = np.bincount(k)[k] != 2
        closed[:] = [c not in set(lab[tid[x][lone]]) for c in range(lab.max()+1)]
    return cross, lab


def split(p, j, w, f, jaw_ids, head, jaw, line, scale, log=print):
    """returns src (old vertex per new vertex), p, j, w, f, report"""
    _, first, ids = np.unique(p, axis=0, return_index=True, return_inverse=True)
    ids = ids.ravel()
    q, J, W = p[first].astype(float), j[first].copy(), w[first].copy()
    tri = ids[f]
    n = len(q)
    good = (tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])
    part = _comp(n, np.r_[tri[:, 0], tri[:, 1]], np.r_[tri[:, 1], tri[:, 2]])
    main = part == np.bincount(part).argmax()
    jw = (np.isin(J, jaw_ids)*W).sum(1)
    up = jw <= .5
    line = np.array(sorted(line), float)
    d = q[:, 1]-np.interp(q[:, 2], line[:, 0], line[:, 1])      # height over the lip line
    body = np.flatnonzero(good & main[tri[:, 0]])
    rigid = np.zeros(n, 'i1')                                    # +1 head, -1 jaw
    cuts = []
    report = dict(tips=0, bridges=0, skipped=0)
    closed = []
    cross, lab = _loops(tri[body], up, closed)
    if len(lab):
        size = np.bincount(lab)
        for c in range(len(size)):
            t = tri[body[cross[lab == c]]]
            v = np.unique(t)
            mid = q[v].mean(0)
            if c == size.argmax() or not closed[c] or np.ptp(q[v], axis=0).max() > .085*scale:
                continue
            # Local patch round this tooth only.
            near = np.linalg.norm(q-mid, axis=1) < .055*scale
            loc = tri[body][near[tri[body]].all(1)]
            def side(positive):
                ok = up == positive
                keep = ok[loc].all(1)
                a = loc[keep]
                cc = _comp(n, np.r_[a[:, 0], a[:, 1]], np.r_[a[:, 1], a[:, 2]])
                got = np.isin(cc, np.unique(cc[v[ok[v]]])) & ok & near
                edge = np.linalg.norm(q[got]-mid, axis=1).max() if got.any() else 0
                return got, edge > .045*scale                    # reaches the patch rim = grows from here
            hi, hi_root = side(True)
            lo, lo_root = side(False)
            if hi_root != lo_root:
                tip, s = (lo, 1) if hi_root else (hi, -1)
                up[tip] = s > 0
                rigid[tip] = s
                rigid[v] = s
                report['tips'] += 1
                continue
            if not hi_root:
                report['skipped'] += 1
                continue
            # Slide the contour along the tooth and keep the thinnest section.
            def section(level, at):
                cr, lb = _loops(loc, d > level)
                best = None
                for k in range(lb.max()+1 if len(lb) else 0):
                    tt = loc[cr[lb == k]]
                    u = np.unique(tt)
                    ctr, ext = q[u].mean(0), np.linalg.norm(np.ptp(q[u], axis=0)[[0, 2]])
                    gap = np.linalg.norm(ctr-at)
                    if best is None or gap < best[0]:
                        best = (gap, ctr, ext, u)
                return best
            base = section(0., mid)
            if base is None:
                report['skipped'] += 1
                continue
            step = .002*scale
            options = [(base[2], 0., base[3])]
            for sign in (1, -1):
                at, small = base[1], base[2]
                for k in range(1, 13):
                    got = section(sign*k*step, at)
                    if got is None or got[0] > .010*scale or got[2] > 1.7*small:
                        break
                    small = min(small, got[2])
                    at = got[1]
                    options.append((got[2], sign*k*step, got[3]))
            level = min(options, key=lambda o: o[0])[1]
            # Everything the sweep passed through is tooth: rigid on its side of the cut.
            tooth = np.unique(np.concatenate([o[2] for o in options]+[v]))
            up[tooth] = d[tooth] > level
            rigid[tooth] = np.where(up[tooth], 1, -1)
            report['bridges'] += 1
            cuts.append(q[tooth].mean(0))
    # Bake the rigid ownership, then separate the triangles that still bridge.
    for s, b in ((1, head), (-1, jaw)):
        J[rigid == s] = [b, 0, 0, 0]
        W[rigid == s] = [1, 0, 0, 0]
    newp, newj, neww, newf = p.copy(), J[ids].copy(), W[ids].copy(), f.copy()
    src = [np.arange(len(p))]
    addp, addj, addw, caps = [], [], [], []
    total = len(p)
    if cuts:
        cross, lab = _loops(tri[body], up)
        size = np.bincount(lab)
        cuts = np.array(cuts)
        for c in range(len(size)):
            rows = body[cross[lab == c]]
            v = np.unique(tri[rows])
            if c == size.argmax() or not (rigid[v] != 0).all():
                continue
            to_up = up[tri[rows]].sum(1) >= 2
            for positive, bone in ((True, head), (False, jaw)):
                mine = rows[to_up == positive]
                if not len(mine):
                    continue
                corner = newf[mine]
                move = up[tri[mine]] != positive
                old, inv = np.unique(corner[move], return_inverse=True)
                corner[move] = total+inv
                newf[mine] = corner
                src.append(old)
                off = np.zeros(3, 'f')
                off[1] = NUDGE if positive else -NUDGE
                addp.append(p[old]+off)
                addj.append(np.tile([bone, 0, 0, 0], (len(old), 1)))
                addw.append(np.tile([1, 0, 0, 0], (len(old), 1)))
                total += len(old)
            # Seam = edges shared by an up-owned and a down-owned triangle round this contour.
            ring = body[np.isin(tri[body], v).any(1)]
            own = up[tri[ring]].sum(1) >= 2
            e = np.stack([tri[ring][:, [0, 1]], tri[ring][:, [1, 2]], tri[ring][:, [2, 0]]], 1).reshape(-1, 2)
            fc = np.stack([newf[ring][:, [0, 1]], newf[ring][:, [1, 2]], newf[ring][:, [2, 0]]], 1).reshape(-1, 2)
            owner = np.repeat(own, 3)
            key = np.sort(e, 1).astype(np.int64) @ [n, 1]
            for positive, bone in ((True, head), (False, jaw)):
                seam = (owner == positive) & np.isin(key, key[owner != positive])
                if seam.sum() < 3:
                    continue
                a = fc[seam]
                pts = q[np.unique(e[seam])]
                src.append(np.array([first[e[seam][0, 0]]]))
                addp.append((pts.mean(0, keepdims=True)+[0, 2*NUDGE if positive else -2*NUDGE, 0]).astype('f'))      # two coincident cap centres would be welded back together by the next solver
                addj.append(np.array([[bone, 0, 0, 0]]))
                addw.append(np.array([[1, 0, 0, 0]]))
                caps.append(np.stack([a[:, 1], a[:, 0], np.full(len(a), total)], 1))
                total += 1
    if caps:
        newf = np.concatenate([newf]+[x.astype(newf.dtype) for x in caps])
    if addp:
        newp = np.concatenate([newp]+addp).astype('f')
        newj = np.concatenate([newj]+addj).astype(j.dtype)
        neww = np.concatenate([neww]+addw).astype('f')
    src = np.concatenate(src)
    report['fixed'] = np.r_[rigid[ids] != 0, np.ones(len(newp)-len(p), bool)]      # popped by the caller
    report.update(added_vertices=len(newp)-len(p), cap_triangles=len(newf)-len(f), rigid=int((rigid != 0).sum()))
    log('mouth', {k: v for k, v in report.items() if k != 'fixed'}, flush=True)
    return src, newp, newj, neww, newf, report


def replace(g, data, arrays):
    """swap accessor contents {index: array}; every accessor owns its bufferView. Returns the new BIN."""
    swap = {}
    for i, a in arrays.items():
        a = np.ascontiguousarray(a)
        acc = g['accessors'][i]
        assert not acc.get('byteOffset') and sum(x.get('bufferView') == acc['bufferView'] for x in g['accessors']) == 1
        acc['count'] = a.size if acc['type'] == 'SCALAR' else len(a)
        if 'min' in acc:
            acc['min'], acc['max'] = a.min(0).tolist(), a.max(0).tolist()
        swap[acc['bufferView']] = a.tobytes()
    out = bytearray()
    for i, v in enumerate(g['bufferViews']):
        s = v.get('byteOffset', 0)
        raw = swap.get(i) or bytes(memoryview(data)[s:s+v['byteLength']])
        if i in swap:
            v.pop('byteStride', None)
        out.extend(bytes(-len(out) % 4))
        v.update(byteOffset=len(out), byteLength=len(raw))
        out.extend(raw)
    return out


def demo():
    """A tube joining an upper and a lower slab must come apart when the lower slab moves; a hanging tip must not."""
    k, rows = 8, 17
    ang = np.arange(k)*2*np.pi/k
    def grid(profile):
        P = np.array([[r*np.cos(a), y, 1+r*np.sin(a)] for r, y in profile for a in ang], 'f')
        F = []
        for i in range(len(profile)-1):
            for m in range(k):
                a, b = i*k+m, i*k+(m+1) % k
                F += [[a, b, a+k], [b, b+k, a+k]]
        return P, np.array(F)
    y = np.linspace(.03, -.03, rows)
    prof = [(r, .03) for r in np.linspace(.12, .01, 12)]+[(.004+.10*abs(t+.008), t) for t in y]+[(r, -.03) for r in np.linspace(.01, .12, 12)]
    P, F = grid(prof)
    # a long lip contour elsewhere on the same mesh plays the main split
    m = 60
    S = np.array([[.12+.01*i, .03 if s else -.03, 1.] for i in range(m) for s in (0, 1)], 'f')
    S[:2] = P[[len(P)-k, 0]]
    G = np.array([[2*i, 2*i+1, 2*i+2] for i in range(m-1)]+[[2*i+1, 2*i+3, 2*i+2] for i in range(m-1)])+len(P)
    P, F = np.concatenate([P, S]), np.concatenate([F, G])
    J = np.zeros((len(P), 4), 'u2')
    W = np.zeros((len(P), 4), 'f')
    J[:, 0], W[:, 0] = P[:, 1] <= 0, 1
    src, p, j, w, f, rep = split(P, J, W, F, [1], 0, 1, [[0, 0], [2, 0]], 1.)
    assert rep['bridges'] == 1 and rep['cap_triangles'] > 0, rep
    moved = p-np.array([0, .3, 0])*(j[:, :1] == 1)*w[:, :1]
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = e[(np.abs(p[e][:, :, 0]) < .1).all(1)]
    ratio = np.linalg.norm(np.diff(moved[e], axis=1)[:, 0], axis=1)/np.maximum(np.linalg.norm(np.diff(p[e], axis=1)[:, 0], axis=1), 1e-5)
    assert ratio.max() < 1.05, ratio.max()
    print('mouth demo ok')


if __name__ == '__main__':
    demo()
