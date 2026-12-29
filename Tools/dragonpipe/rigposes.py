"""The mandatory rig test poses applied to any game GLB, independent of its clips.
usage: DRAGONPIPE_SPECIES=dragon_j_adult py rigposes.py <game.glb> [tag] [--no-render] -> qa/rigposes/<model><tag>.png + stretch numbers
module: pose_tracks(G) -> {pose: skin matrices (1, joints, 4, 4)} for weight solving."""
import sys, json, subprocess, pathlib, copy
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from glbskin import GlbRig, qmat
from mh_common import read, write, add_acc
ROOT = HERE.parents[1]
unit = lambda v: np.asarray(v, float)/np.linalg.norm(v)


def rot(axis, deg):
    a = unit(axis); r = np.radians(deg); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(r)*K + (1-np.cos(r))*K@K


def between(a, b):
    a, b = unit(a), unit(b); c = np.cross(a, b); s = np.linalg.norm(c)
    return np.eye(3) if s < 1e-9 else rot(c, np.degrees(np.arctan2(s, a @ b)))


def quat(M):
    w, v = np.linalg.eigh(np.array([
        [M[0,0]-M[1,1]-M[2,2], 0, 0, 0], [M[0,1]+M[1,0], M[1,1]-M[0,0]-M[2,2], 0, 0],
        [M[0,2]+M[2,0], M[1,2]+M[2,1], M[2,2]-M[0,0]-M[1,1], 0], [M[2,1]-M[1,2], M[0,2]-M[2,0], M[1,0]-M[0,1], M.trace()]])/3)
    return v[:, 3]


X, Y, Z = np.eye(3)
# wing plane (up-arm direction, span, membrane side), elbow angle factor, finger spread factor, finger-to-forearm start angle.
# Joints turn only inside the wing plane, so panels open and close like a real wing (no twist), whatever the sculpted rest fold is.
WING = dict(tpose=((1, .05, -.25), (1, 0, 0), (0, 0, -1), 1.25, 1.1, None), folded=((.18, .3, -.93), (0, 1, 0), (.12, 0, -1), .5, .5, 14))


def frame(d, n):
    d = unit(d); n = unit(n - (n @ d)*d); return np.stack([d, n, np.cross(d, n)], 1)


class Poser:
    def __init__(s, G):
        s.G = G; s.n = G.jnames; s.ix = {n: i for i, n in enumerate(s.n)}; node = {j: k for k, j in enumerate(G.joints)}
        s.par = [node.get(G.parent.get(j), -1) for j in G.joints]
        s.rest = np.stack([np.linalg.inv(m) for m in G.ibm]); s.H = s.rest[:, :3, 3]

    def solve(s, turn, aim, keep, move=(0, 0, 0)):
        """turn {bone: R world delta}, aim {bone: (tip bone, direction)}, keep = bones holding their rest orientation"""
        memb = {}
        if any(n.startswith('wing_finger') for n in turn):     # a membrane bone lies between two fingers: follow both (as poses.py does)
            D = lambda i: unit(s.H[next(k for k in range(len(s.n)) if s.par[k] == i and s.n[k][:11] == 'wing_finger')]-s.H[i])
            for i, n in enumerate(s.n):
                q = n.split('_')
                if n.startswith('wing_membrane') and len(q) == 5 and any(s.par[k] == i for k in range(len(s.n))):
                    k, j, side = int(q[2]), q[3], q[4]; b = s.ix[f'wing_finger_{k}_{j}_{side}']; a = s.ix[f'wing_finger_{k-1}_{j}_{side}'] if k > 1 else s.ix['wing_upperarm_'+side]
                    da = D(a) if k > 1 else unit(s.H[a]-s.H[s.ix['wing_forearm_'+side]]); dm = unit(s.H[next(c for c in range(len(s.n)) if s.par[c] == i)]-s.H[i])
                    memb[i] = (a, b, da, D(b), np.linalg.lstsq(np.c_[da, D(b)], dm, rcond=None)[0], dm)
        A = np.zeros((len(s.n), 3, 3)); W = np.zeros((len(s.n), 4, 4))
        for i, n in enumerate(s.n):
            p = s.par[i]; a = A[p] if p >= 0 else np.eye(3)
            if n in turn: a = a @ turn[n]
            if n in keep: a = np.eye(3)
            if n in aim:
                tip, d, *plane = aim[n]; r = s.H[s.ix[tip]]-s.H[i]
                a = frame(d, plane[1]) @ frame(r, plane[0]).T if plane else between(a @ r, d) @ a
            if i in memb and memb[i][0] < i and memb[i][1] < i:
                f, g, da, db, co, dm = memb[i]; n0 = np.cross(da, db); d = co[0]*A[f] @ da + co[1]*A[g] @ db; nt = unit(A[f] @ n0) + unit(A[g] @ n0)
                a = frame(d, nt) @ frame(dm, n0).T if n.startswith('wing_membrane_1_') else between(a @ dm, d) @ a      # the inner panel folds most: keep it in the wing plane
            A[i] = a; W[i] = np.eye(4); W[i, :3, :3] = a @ s.rest[i, :3, :3]
            W[i, :3, 3] = s.H[i] if p < 0 else W[p, :3, 3] + A[p] @ (s.H[i]-s.H[p])
            if n == 'pelvis': W[i, :3, 3] += np.array(move)
        return W

    def clip(s, name, t):       # T-pose over-extends wings that were sculpted half folded, so "open" is the species' own glide
        W = s.G.world(name, t); M = np.stack([W[j] for j in s.G.joints]); r = s.G.parent.get(s.G.joints[0])
        if r is not None: M[:, :3, 3] -= s.G.world()[r][:3, 3]
        return M

    def poses(s):
        ax = lambda pre: sorted(n for n in s.n if n.startswith(pre) and n[len(pre):].isdigit())
        neck, tail, spine = ax('neck_'), ax('tail_'), ax('spine_'); tongue = ax('tongue_'); leg = s.H[s.ix['thigh_L']]-s.H[s.ix['foot_L']]
        def chain(names, axis, deg): return {n: rot(axis, deg/len(names)) for n in names}
        def wings(key):
            aim, turn = {}, {}; k = max(int(n.split('_')[2]) for n in s.n if n.startswith('wing_finger_')); u, span, aft, elbow, spread, start = WING[key]
            for side, m in (('L', 1), ('R', -1)):
                h = lambda n: s.H[s.ix[n+'_'+side]]; f = lambda v: np.array([m*v[0], v[1], v[2]], float)
                up, fo = h('wing_forearm')-h('wing_upperarm'), h('wing_hand')-h('wing_forearm'); g = [h(f'wing_finger_{q}_02')-h('wing_hand') for q in range(1, k+1)]
                n0 = unit(np.cross(h('wing_hand')-h('wing_upperarm'), np.mean(g, 0)))
                ang = lambda a, b: np.degrees(np.arctan2(n0 @ np.cross(a, b), a @ b - (a @ n0)*(b @ n0)))
                aim['wing_upperarm_'+side] = ('wing_forearm_'+side, f(u), n0, np.cross(f(span), f(aft)))
                e = ang(fo, -up); e2 = np.sign(e)*min(abs(e)*elbow, max(165, abs(e))); turn['wing_forearm_'+side] = rot(n0, e-e2)
                phi = np.array([ang(-fo, v) for v in g]); sg = np.sign(phi[-1]-phi[0]); d = (start*sg if start else phi[0]) + (phi-phi[0])*spread - phi
                turn['wing_hand_'+side] = rot(n0, d[-1]); turn.update({f'wing_finger_{q+1}_01_{side}': rot(n0, d[q]-d[-1]) for q in range(k)})
            return turn, aim
        feet = {f'{n}_{q}' for n in ('hand', 'foot') for q in 'LR'}
        sit = {}
        for q, m in (('L', 1), ('R', -1)):
            sit['thigh_'+q] = ('shin_'+q, (.35*m, -.25, .9)); sit['shin_'+q] = ('foot_'+q, (.05*m, -.65, -.75))
            sit['upperarm_'+q] = ('forearm_'+q, s.H[s.ix['forearm_'+q]]-s.H[s.ix['upperarm_'+q]]); sit['forearm_'+q] = ('hand_'+q, s.H[s.ix['hand_'+q]]-s.H[s.ix['forearm_'+q]])
        nk = lambda d: {**chain(spine, Y, d*.2), **chain(neck, Y, d*.65), 'head': rot(Y, d*.15)}
        return dict(tpose=s.solve(*wings('tpose'), ()), open=s.clip('glide', 1.2), folded=s.solve(*wings('folded'), ()),
            neckL=s.solve(nk(90), {}, feet), neckR=s.solve(nk(-90), {}, feet), tail=s.solve(chain(tail, Y, 200), {}, ()),
            sit=s.solve({'pelvis': rot(X, -28), **chain(neck, X, 20), **chain(tail[:5], X, 28)}, sit, feet, (0, -.35*leg[1], 0)),
            roar=s.solve({**chain(neck, X, -18), 'jaw': rot(X, 30), **chain(tongue, X, -14)}, {}, ()))


def pose_tracks(G):
    return {'pose_'+k: (W @ G.ibm)[None] for k, W in Poser(G).poses().items()}


def skin(m, S):
    M = sum(m['W'][:, k, None, None]*S[m['J'][:, k]] for k in range(4)); return np.einsum('vij,vj->vi', M[:, :3, :3], m['P']) + M[:, :3, 3]


def stretch(G, m, poses):
    P, F = m['P'], m['F']; e = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)
    size = np.ptp(P, axis=0).max(); L = np.linalg.norm(P[e[:, 0]]-P[e[:, 1]], axis=1); dom = m['J'][np.arange(len(P)), m['W'].argmax(1)]; rep = {}
    for k, W in poses.items():
        Q = skin(m, W @ G.ibm); l = np.linalg.norm(Q[e[:, 0]]-Q[e[:, 1]], axis=1)
        bad = (l > 3*L) & (l-L > .004*size)         # visible: tripled AND longer by 0.4 % of the body
        b, c = np.unique(dom[e[bad].ravel()], return_counts=True); o = np.argsort(-c)[:5]
        rep[k] = dict(edges=int(bad.sum()), max_growth_pct=round(float((l-L).max()/size*100), 2), bones=[(G.jnames[b[i]], int(c[i])) for i in o])
    return rep


def render(path, tag=''):
    from run import blender_environment, blender_lock
    import settings as S
    from PIL import Image, ImageDraw
    TMP = pathlib.Path(__file__).resolve().parents[1]/'tmp'/'rigposes'; TMP.mkdir(parents=True, exist_ok=True); OUT = ROOT/'qa/rigposes'; OUT.mkdir(parents=True, exist_ok=True)
    G = GlbRig(path); name = pathlib.Path(path).name[:-len('_game.glb')]+tag; px = next(k for k in G.meshes if k.endswith('_Proxy')); m = G.meshes[px]
    P = Poser(G); poses = P.poses(); g = copy.deepcopy(G.g); data = bytearray(G.b); keys = list(poses)
    t = add_acc(g, data, (np.arange(len(keys), dtype=np.float32)*(10/30))[:, None], 5126, 'SCALAR', True); ch, sm = [], []
    for i, j in enumerate(G.joints):
        Q, T = [], []
        for k in keys:
            W = poses[k]; L = (np.linalg.inv(W[P.par[i]]) if P.par[i] >= 0 else np.eye(4)) @ W[i]; q = quat(L[:3, :3]); Q.append(q if not Q or q @ Q[-1] >= 0 else -q); T.append(L[:3, 3])
        for path_, v, ty in (('rotation', Q, 'VEC4'), ('translation', T, 'VEC3')):
            ch.append(dict(sampler=len(sm), target=dict(node=j, path=path_))); sm.append(dict(input=t, output=add_acc(g, data, np.array(v, np.float32), 5126, ty), interpolation='LINEAR'))
    g['animations'].append(dict(name='rigposes', channels=ch, samplers=sm)); tmp = TMP/f'{name}.glb'; write(tmp, g, data)
    WH = (520, 420); size = float(np.ptp(m['P'], axis=0).max()); shots = []; root = G.parent.get(G.joints[0]); off = G.world()[root][:3, 3] if root is not None else np.zeros(3)
    view = dict(tpose=(0, 1, .35), open=(.5, .35, 1), folded=(.8, .4, .6), neckL=(.2, .8, 1), neckR=(-.2, .8, 1), tail=(-.6, .8, -1), sit=(1, .15, .35), roar=(.7, .1, .8))
    for i, k in enumerate(keys):
        Q = skin(m, poses[k] @ G.ibm); d = unit(view[k]); r = unit(np.cross(Y, d)); u = np.cross(d, r); c = (Q.max(0)+Q.min(0))/2; tgt = c
        if k == 'roar': h = P.ix['head']; tgt = poses[k][h][:3, 3] + unit(poses[k][h][:3, 3]-poses[k][P.ix['neck_05']][:3, 3])*size*.03; o = size*.32
        else: o = max(np.ptp(Q @ r), np.ptp(Q @ u)*WH[0]/WH[1])*1.04; tgt = c + r*((Q @ r).max()+(Q @ r).min()-2*c @ r)/2 + u*((Q @ u).max()+(Q @ u).min()-2*c @ u)/2
        shots.append(dict(name=f'{name}_{k}', clip='rigposes', t=i/3, target=(tgt+off).tolist(), dir=d.tolist(), ortho=float(o), res=list(WH)))
    h = P.ix['head']; W = G.world('blink', .18)[G.joints[h]][:3, 3]
    shots.append(dict(name=f'{name}_blink', clip='blink', t=.18, target=W.tolist(), dir=[.75, .15, .8], ortho=size*.28, res=list(WH)))
    jp = TMP/f'{name}.json'; jp.write_text(json.dumps(dict(glb=str(tmp), out_dir=str(TMP), hide=['LOD1', 'LOD2', 'LOD3'], shots=shots)))
    with blender_lock(), (TMP/f'{name}.log').open('w') as log:
        r = subprocess.run([S.BLENDER, '-b', '--factory-startup', '--python-exit-code', '1', '--python', str(HERE/'bl_clip_render.py'), '--', str(jp)], stdout=log, stderr=subprocess.STDOUT, env=blender_environment(TMP))
    tmp.unlink(); assert r.returncode == 0, TMP/f'{name}.log'
    sheet = Image.new('RGB', (WH[0]*3, WH[1]*3), 'white')
    for i, s in enumerate(shots):
        im = Image.open(TMP/f"{s['name']}.png").convert('RGB'); ImageDraw.Draw(im).text((6, 6), s['name'], fill=(255, 0, 0)); sheet.paste(im, (i % 3*WH[0], i//3*WH[1]))
    sheet.save(OUT/f'{name}.jpg', quality=88); return stretch(G, m, poses)


if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if not x.startswith('--')]; p = a[0]
    if '--no-render' in sys.argv: G = GlbRig(p); m = next(v for k, v in G.meshes.items() if k.endswith('_Proxy')); rep = stretch(G, m, Poser(G).poses())
    else: rep = render(p, a[1] if len(a) > 1 else '')
    print(pathlib.Path(p).stem, {k: (v['edges'], v['max_growth_pct'], v['bones'][:3]) for k, v in rep.items()})
