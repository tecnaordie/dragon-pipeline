"""Keep the sleeping blanket wings out of the tail and torso: capsule collision measured on the posed skeleton, CEM search.
usage: python collide_fit.py <species> [iterations]"""
import json, sys, pathlib, numpy as np
sp = sys.argv[1]; iters = int(sys.argv[2]) if len(sys.argv) > 2 else 60
sys.argv = ['x', sp]
from pipeline import load_mesh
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
SPACE.update(bl_curl=4, wing_short=.07, tail=25, tail_up=10, wing_hug=.04, turn=22, neck=16, head_turn=22, look=14,
             drop=.02, front_z=.025, front_x=.02, hind_z=.02, leg_x=.02, body_roll=7, head_yaw=10, head_roll=10)
start = dict(cfg['sleep'])
base_sl = {k: float(start.get(k, start.get(k[:-2], {'leg_x': .022}.get(k, 0)))) for k in SPACE}
keys = list(SPACE); mu = np.array([base_sl[k] for k in keys]); sd = np.array([SPACE[k] for k in keys], float)
start_vec = mu.copy()
best = (cost(base_sl, base_sl)[0], mu.copy())
print('start', {k: round(float(v), 3) for k, v in cost(base_sl, base_sl)[1].items()})
for it in range(iters):
    X = mu + rng.standard_normal((48, len(keys)))*sd
    lim = np.array([SPACE[k] for k in keys])*1.3
    X = np.clip(X, start_vec - lim, start_vec + lim)
    X[:, keys.index('wing_short')] = np.clip(X[:, keys.index('wing_short')], .65, .9)
    score = [cost(dict(zip(keys, map(float, x))), base_sl)[0] for x in X]
    order = np.argsort(score)[:8]
    if score[order[0]] < best[0]: best = (score[order[0]], X[order[0]].copy())
    mu, sd = X[order].mean(0), X[order].std(0) + np.array([SPACE[k] for k in keys])*.03
sl = {k: round(float(v), 3) for k, v in zip(keys, best[1])}
print('end', {k: round(float(v), 3) for k, v in cost(sl, base_sl)[1].items()})
path = pathlib.Path(__file__).parent/'species'/f'{sp}.json'
d = json.loads(path.read_text()); d['sleep'].update(sl); path.write_text(json.dumps(d, indent=1))
