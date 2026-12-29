"""Keep the left and right wing on their own side of the body in every clip: per key the smallest outward turn, half at the shoulder and half at the
elbow, that puts all outer-wing vertices past the mid plane; smoothed in time. Clip data only, no mesh or weight change.
usage: py wing_apart.py <in.glb> <out.glb> [--margin .008] [--clips a,b] [--check]      --check only prints the deepest crossing per clip (fraction of size)"""
import sys, argparse, numpy as np
from scipy import ndimage as ndi
from glbskin import GlbRig, qmat
from mh_common import read, write, add_acc


def rodr(a, t):
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]); return np.eye(3)+np.sin(t)*K+(1-np.cos(t))*K @ K


def quat(R):
    from scipy.spatial.transform import Rotation as Q; return Q.from_matrix(R).as_quat()


class Side:
    def __init__(s, G, q):
        ix = {n: i for i, n in enumerate(G.jnames)}; nm = next(k for k in G.meshes if k.endswith('LOD2')); m = G.meshes[nm]; s.name = nm; s.q = q
        far = np.array([n.startswith(('wing_forearm', 'wing_hand', 'wing_finger', 'wing_membrane')) and n.endswith('_'+q) for n in G.jnames]); v = np.flatnonzero((m['W']*far[m['J']]).sum(1) > .9)
        s.P, s.J, s.W = m['P'][v], m['J'][v], m['W'][v]; s.sh, s.el, s.rt = (G.joints[ix[n+q]] for n in ('wing_upperarm_', 'wing_forearm_', 'wing_root_'))

    def at(s, G, W):
        S = np.stack([W[j] @ G.ibm[k] for k, j in enumerate(G.joints)]); M = (s.W[:, :, None, None]*S[s.J]).sum(1); return np.einsum('vij,vj->vi', M[:, :3, :3], s.P)+M[:, :3, 3]


def state(G, clip, t, sides):
    W = G.world(clip, t); a, b = (W[s.rt][:3, 3] for s in sides); X = a-b; X /= np.linalg.norm(X); mid = (a+b)/2; r = []
    for s, sg in zip(sides, (1, -1)):
        p = s.at(G, W); S, E = W[s.sh][:3, 3], W[s.el][:3, 3]; d = p.mean(0)-S; ax = np.cross(d, sg*X); r.append((p, S, E, ax/(np.linalg.norm(ax)+1e-9), sg*X, mid))
    return W, r


def depth(r, th):
    p, S, E, ax, X, mid = r; A = rodr(ax, th/2); p1 = S+(p-S) @ A.T; E1 = S+A @ (E-S); return float(((E1+(p1-E1) @ A.T-mid) @ X).min())


def lids(G, g, b):
    """roar opened the lids past the socket, so the lower lid came out in the mouth and the cheek: narrow the eyes a little instead"""
    from scipy.spatial.transform import Rotation as Q
    A = {a['name']: a for a in g['animations']}; n = 0
    for q in ('eyelid_lower_L', 'eyelid_lower_R', 'eyelid_upper_L', 'eyelid_upper_R'):
        nd = G.joints[G.jnames.index(q)]; r0 = Q.from_quat(G.nodes[nd].get('rotation', [0, 0, 0, 1])); f = lambda c: next(A[c]['samplers'][x['sampler']] for x in A[c]['channels'] if x['target'] == {'node': nd, 'path': 'rotation'}); rv = lambda c: (r0.inv()*Q.from_quat(G._cacc(f(c)['output']).astype(float))).as_rotvec(); sh = rv('blink'); sh = sh[np.linalg.norm(sh, axis=1).argmax()]; o = rv('roar'); w = -(o @ sh)/(sh @ sh)
        if w.max() < .02: continue
        f('roar')['output'] = add_acc(g, b, (r0*Q.from_rotvec(np.clip(w/w.max(), 0, 1)[:, None]*sh*(.16 if 'lower' in q else .06))).as_quat().astype(np.float32), 5126, 'VEC4'); n += 1
    return n


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('src'); ap.add_argument('dst', nargs='?'); ap.add_argument('--margin', type=float, default=.008); ap.add_argument('--clips'); ap.add_argument('--skip', default=''); ap.add_argument('--check', action='store_true'); o = ap.parse_args()
    G = GlbRig(o.src); g, b = read(o.src); b = bytearray(b); sides = [Side(G, 'L'), Side(G, 'R')]; size = np.ptp(G.meshes[sides[0].name]['P'], axis=0).max(); mg = o.margin*size; hit = False; out = []
    for ai, an in enumerate(g['animations']):
        c = an['name']
        if o.clips and c not in o.clips.split(',') or c in o.skip.split(','): continue
        ch = {x['target']['node']: x for x in an['channels'] if x['target']['path'] == 'rotation'}; ts = G._cacc(an['samplers'][ch[sides[0].sh]['sampler']]['input']).ravel(); St = [state(G, c, t, sides) for t in ts]; d0 = np.array([[depth(r, 0) for r in s[1]] for s in St]).min()/size
        if o.check: out.append(f'{c} {d0:+.3f}'); continue
        need = np.zeros(len(ts))
        for i, (_, rs) in enumerate(St):
            for r in rs:
                for th in np.radians(np.arange(0, 71, 1.5)):
                    if depth(r, th) >= mg: break
                need[i] = max(need[i], th)
        if need.max() == 0: out.append(f'{c} ok {d0:+.3f}'); continue
        dt = ts[1]-ts[0]; loop = c not in ('takeoff', 'land', 'roar'); k = max(1, int(round(.12/dt))); md = 'wrap' if loop else 'nearest'; y = need[:-1] if loop else need; y = ndi.maximum_filter1d(y, 2*k+1, mode=md); y = ndi.gaussian_filter1d(y, k*.6, mode=md); y = np.r_[y, y[0]] if loop else y; hit = True
        for si, s in enumerate(sides):
            for nd in (s.sh, s.el):
                sm = an['samplers'][ch[nd]['sampler']]; tq = G._cacc(sm['input']).ravel(); v = G._cacc(sm['output']).astype(float).copy(); v = v if len(v) == len(ts) else np.stack([G._sample(c, t)[(nd, 'rotation')] for t in ts]); q = []
                for i in range(len(ts)): W, rs = St[i]; Rp = W[G.parent[nd]][:3, :3]; q.append(quat(Rp.T @ rodr(rs[si][3], y[i]/2) @ Rp @ qmat(v[i]/np.linalg.norm(v[i]))))
                q = np.array(q)
                for i in range(1, len(q)): q[i] *= -1 if q[i] @ q[i-1] < 0 else 1
                an['samplers'].append(dict(sm, input=an['samplers'][ch[sides[0].sh]['sampler']]['input'], output=add_acc(g, b, q.astype(np.float32), 5126, 'VEC4'))); ch[nd]['sampler'] = len(an['samplers'])-1
        out.append(f'{c} {d0:+.3f} turn {np.degrees(y).max():.0f}')
    print(o.src.split('/')[-1], '|', '; '.join(out))
    if o.dst and not o.check: hit |= lids(G, g, b) > 0
    if hit and o.dst: write(o.dst, g, b)


if __name__ == '__main__': main()
