"""Sleep pose search scored by REAL triangle intersections (Blender BVH) plus silhouette terms.
usage: python overlap_fit.py <species> [iterations]"""
import json, sys, pathlib, numpy as np
sp = sys.argv[1]; iters = int(sys.argv[2]) if len(sys.argv) > 2 else 60
sys.argv = ['x', sp]
from pipeline import load_mesh, ground
from adult import *
import adult
g, data = read(out/f'{sp}_game.glb'); p, j, w, f = load_mesh(g, data, 0)
dom = j[np.arange(len(p)), w.argmax(1)]
rng = np.random.default_rng(1)

def seg_dist(q, a, b):
    ab = b - a; t = np.clip((q - a) @ ab / max(ab @ ab, 1e-9), 0, 1)
    return np.linalg.norm(q - a - t[:, None]*ab, axis=1)

# Every limb, torso, neck and tail bone is a capsule. A vertex only counts when it sinks DEEPER than it does at rest,
# so joints and overlapping armour that already touch in the model are free and only new intersections are punished.
PARTS = ('tail_', 'spine_', 'neck_', 'pelvis', 'clavicle', 'upperarm', 'forearm', 'hand_', 'thigh', 'shin', 'foot', 'head')
caps = []
for i, n in enumerate(names):
    if n.startswith(PARTS) and (dom == i).sum() > 20 and np.linalg.norm(T[i]-H[i]) > 1e-3:
        caps.append((i, n, float(np.percentile(seg_dist(p[dom == i], H[i], T[i]), 70))))
is_wing = np.array([names[b].startswith(('wing_finger', 'wing_hand', 'wing_membrane', 'wing_forearm')) for b in dom])
body = np.array([names[b].startswith(PARTS) for b in dom])
wing = np.concatenate([rng.choice(np.flatnonzero(is_wing), 2000, replace=False), rng.choice(np.flatnonzero(body), 3500, replace=False)])
wv = is_wing[wing]; left = p[wing, 0] > 0
def sink(q, D):
    out_ = np.zeros((len(q), len(caps)), np.float32)
    for k, (i, n, r) in enumerate(caps):
        a, b = (D[i, :3, :3] @ v + D[i, :3, 3] for v in (H[i], T[i]))
        out_[:, k] = np.maximum(r - seg_dist(q, a, b), 0)
    return out_
rest_sink = sink(p[wing], np.tile(np.eye(4), (len(names), 1, 1)))
snout = np.flatnonzero((dom == idx['head']) & (p[:, 2] > np.percentile(p[dom == idx['head'], 2], 92)))
paws = np.flatnonzero([names[b].startswith(('hand_', 'toe_front')) for b in dom])
tip = np.flatnonzero([names[b] in ('tail_11', 'tail_12') for b in dom])
extra = np.concatenate([snout, rng.choice(paws, min(400, len(paws)), replace=False), tip]); ns, npw = len(snout), min(400, len(paws))

torso = rng.choice(np.flatnonzero([names[b].startswith(('spine', 'pelvis')) for b in dom]), 800, replace=False)
def skin(sel, D):
    ph = np.c_[p[sel], np.ones(len(sel))]
    return sum(w[sel, k:k+1]*np.einsum('nij,nj->ni', D[j[sel, k], :3], ph) for k in range(4))

def measure():
    D = adult.pose('sleep', .25)
    q = skin(wing, D); e = skin(extra, D)
    depth = np.maximum(sink(q, D) - rest_sink - .008, 0).max(1)
    gap = np.full(len(q), 9.)
    for i, n, r in caps:
        if n.startswith(('spine', 'tail', 'pelvis', 'thigh')):
            a, b = (D[i, :3, :3] @ v + D[i, :3, 3] for v in (H[i], T[i]))
            gap = np.minimum(gap, seg_dist(q, a, b) - r)
    under = np.maximum(p[:, 1].min() - q[:, 1], 0)
    from scipy.spatial import cKDTree
    cross = (cKDTree(q[wv & left]).query(q[wv & ~left])[0] < .012*adult.scale).mean()
    sn, pw, tl = e[:ns].mean(0), e[ns:ns+npw], e[ns+npw:].mean(0)
    pose_ = dict(chin=np.linalg.norm(pw - sn, axis=1).min(), curl=np.linalg.norm((tl - sn)[[0, 2]]),
                 lift=max(np.percentile(skin(torso, D)[:, 1], 6) - p[:, 1].min() - .012, 0))
    return depth, gap[wv], under, cross, pose_

def cost(sl, base_sl):
    cfg['sleep'].update(sl)
    depth, gap, under, cross, ps = measure()
    c = dict(inside=(depth > 0).mean()*300 + depth.mean()*900,
             floating=np.clip(gap - .03, 0, .4).mean()*20,
             ground=under.mean()*600 + under.max()*30, lift=ps['lift']*900,
             crossing=cross*60,
             chin=max(ps['chin'] - .09, 0)*25, curl=max(ps['curl'] - .25, 0)*25,
             keep=sum(abs(sl[k]-base_sl[k])/SPACE[k] for k in sl)*.03)
    return sum(c.values()), c

SPACE = {}
for s in 'LR':
    SPACE.update({f'bl_yaw_{s}': 14, f'bl_pitch_{s}': 12, f'bl_up_{s}': .5, f'bl_wrap_{s}': 6})
SPACE.update(hind_turn=20, paw_turn=14, bl_curl=4, wing_short=.07, tail=25, tail_up=10, wing_hug=.04, turn=22, neck=16, head_turn=22, look=14,
             drop=.02, front_z=.025, front_x=.02, hind_z=.02, leg_x=.02, body_roll=7, head_yaw=10, head_roll=10)
start = dict(cfg['sleep'])
base_sl = {k: float(start.get(k, start.get(k[:-2], {'leg_x': .022}.get(k, 0)))) for k in SPACE}

import subprocess, os
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent/'dragonpipe'))
os.environ.setdefault('DRAGONPIPE_SPECIES', 'dragon_j_adult')
import settings as S
TMP = pathlib.Path(__file__).resolve().parents[1]/'tmp'/'overlap'; TMP.mkdir(parents=True, exist_ok=True)
lp, lj, lw, lf = load_mesh(g, data, int(os.environ.get('LOD', '0')))  # 0 proxy, 2 = LOD2 (fast): the real surface, cheap enough to intersect hundreds of times
ldom = lj[np.arange(len(lp)), lw.argmax(1)]
def group_of(n):
    side = n[-2:] if n.endswith(('_L', '_R')) else ''
    if n.startswith('wing'): return 'wing'+side
    if n.startswith(('clavicle', 'upperarm')): return 'upperarm'+side
    if n.startswith(('forearm', 'hand', 'toe_front', 'claw_front')): return 'forearm'+side
    if n.startswith('thigh'): return 'thigh'+side
    if n.startswith(('shin', 'foot', 'toe', 'claw')): return 'shin'+side
    for key in ('spine', 'pelvis', 'chest', 'belly'):
        if n.startswith(key): return 'torso'
    if n.startswith('neck'): return 'neck'
    if n.startswith('tail'): return 'tail'
    return 'head'
gn = [group_of(n) for n in names]; gl_ = sorted(set(gn)); G = np.array([gl_.index(x) for x in gn]); ng = len(gl_)
weight = np.ones((ng, ng)); np.fill_diagonal(weight, 0)
for a_ in range(ng):
    for b_ in range(ng):
        pair = {gl_[a_][:4], gl_[b_][:4]}
        if pair == {'wing', 'tail'}: weight[a_, b_] = 5       # most visible defect
        elif 'wing' in pair and pair & {'neck', 'head', 'tors'}: weight[a_, b_] = 6
        elif 'wing' in pair and 'thig' in pair: weight[a_, b_] = 2

dips = []
spread = []
def surfaces(candidates):
    V = []
    ph = np.c_[lp, np.ones(len(lp))].astype(np.float32)
    for sl in candidates:
        cfg['sleep'].update(sl); D = adult.pose('sleep', .25).astype(np.float32)
        V.append(sum(lw[:, k:k+1]*np.einsum('nij,nj->ni', D[lj[:, k], :3], ph) for k in range(4)).astype(np.float32))
    np.savez(TMP/'in.npz', v=np.stack(V), f=lf, g=G[ldom])
    from scipy.spatial import cKDTree
    isw = np.isin(G[ldom], [gl_.index('wing_L'), gl_.index('wing_R')]); isb = np.isin(G[ldom], [gl_.index(k) for k in ('torso', 'tail', 'thigh_L', 'thigh_R')])
    spread[:] = [float(np.maximum(cKDTree(v_[isb]).query(v_[isw][::4])[0] - .14*adult.scale, 0).mean()) for v_ in V]   # a blanket lies on the body
    dips[:] = [max(float(ground - v_[:, 1].min()) - .012*adult.scale, 0) for v_ in V]   # ground_fit refuses deep dips
    wm, tm = G[ldom] == gl_.index('wing_L'), G[ldom] == gl_.index('torso')
    wm |= G[ldom] == gl_.index('wing_R')
    dips[:] = [(d_, max(float(np.percentile(v_[wm, 1], 98) - np.percentile(v_[tm, 1], 98)) - .05*adult.scale, 0)) for d_, v_ in zip(dips, V)]   # blanket, not sails
    r = subprocess.run([S.BLENDER, '-b', '--factory-startup', '--python-exit-code', '1', '--python',
                        str(pathlib.Path(__file__).parent/'bl_pairs.py'), '--', str(TMP/'in.npz'), str(TMP/'out.npy')], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return np.load(TMP/'out.npy').reshape(len(candidates), ng, ng)

eye = np.tile(np.eye(4, dtype=np.float32), (len(names), 1, 1))
if cfg['sleep'].get('fold2d'):
    for k, step in dict(fold_close=.06, fold_fan=6, fold_upper=20, fold_fore=14, fold_hand=14, wing_face_up=.6).items():
        SPACE[k] = step; base_sl[k] = float(cfg['sleep'].get(k, {'fold_close': .95, 'fold_fan': 8, 'wing_face_up': .9}.get(k, 0)))
    for s_ in 'LR': SPACE[f'bl_yaw_{s_}'] = 14; SPACE[f'bl_pitch_{s_}'] = 14
if os.environ.get('WINGS_ONLY'): SPACE = {k: v for k, v in SPACE.items() if k.startswith(('bl_', 'wing_', 'fold_'))}
keys = list(SPACE); start_vec = np.array([base_sl[k] for k in keys]); sd = np.array([SPACE[k] for k in keys], float)*.8
rest_pairs = None
def rest():
    np.savez(TMP/'in.npz', v=lp[None].astype(np.float32), f=lf, g=G[ldom])
    subprocess.run([S.BLENDER, '-b', '--factory-startup', '--python', str(pathlib.Path(__file__).parent/'bl_pairs.py'), '--', str(TMP/'in.npz'), str(TMP/'out.npy')], capture_output=True)
    return np.load(TMP/'out.npy').reshape(ng, ng)
rest_pairs = rest()
def score(candidates):
    pairs = surfaces(candidates)
    out_ = []
    for sl, M, dip, far in zip(candidates, pairs, dips, spread):
        total, c = cost(sl, base_sl)                  # keeps the silhouette: belly down, chin on paws, tail to snout
        raw = np.maximum(M - np.triu(rest_pairs), 0)
        hit = float((raw*np.triu(weight + weight.T)/2).sum())
        out_.append((total - c['inside'] + hit*.06 + far/adult.scale*1500 + dip[0]/adult.scale*3000 + dip[1]/adult.scale*400, int(raw[np.triu(weight) > 0].sum())))
    return out_

lim = np.array([SPACE[k] for k in keys])*1.5
mu = start_vec.copy()
first = score([dict(zip(keys, map(float, start_vec)))])[0]
best = (first[0], start_vec.copy(), first[1])
print('start intersections', first[1], 'cost', round(first[0], 1), flush=True)
rng = np.random.default_rng(3)
for it in range(iters):
    X = np.clip(mu + rng.standard_normal((40, len(keys)))*sd, start_vec - lim, start_vec + lim)
    X[:, keys.index('wing_short')] = np.clip(X[:, keys.index('wing_short')], .65, 1.)
    sc = score([dict(zip(keys, map(float, x))) for x in X])
    order = np.argsort([s_[0] for s_ in sc])[:8]
    if sc[order[0]][0] < best[0]: best = (sc[order[0]][0], X[order[0]].copy(), sc[order[0]][1])
    mu, sd = X[order].mean(0), X[order].std(0) + np.array([SPACE[k] for k in keys])*.04
    if it % 5 == 4:
        print(it+1, 'best intersections', best[2], 'cost', round(best[0], 1), flush=True)
        sl = {k: round(float(v), 3) for k, v in zip(keys, best[1])}
        path = pathlib.Path(__file__).parent/'species'/f'{sp}.json'
        d = json.loads(path.read_text()); d['sleep'].update(sl); path.write_text(json.dumps(d, indent=1))
