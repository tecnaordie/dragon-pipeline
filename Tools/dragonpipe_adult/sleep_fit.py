"""Search sleep-pose parameters for a curled dragon: on its belly, tail wrapped to the snout, wings tight on the back.
usage: python sleep_fit.py <species>_adult [iterations]   (needs an existing final_v2 game GLB; writes species/<name>.json "sleep")"""
import json, sys
import numpy as np
from pipeline import load_mesh
from adult import *
import adult

iters = int(sys.argv[2]) if len(sys.argv) > 2 else 40
g, data = read(out/f'{species}_game.glb')
p, j, w, f = load_mesh(g, data, 0)
dom = j[np.arange(len(p)), w.argmax(1)]
part = lambda *pre: np.array([names[k].startswith(pre) for k in range(nb)])[dom]
wing, torso, head, tail = part('wing'), part('spine', 'pelvis'), part('head', 'jaw'), part('tail')
rng = np.random.default_rng(0)
edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]]])
# Tears sit where the dominant bone changes, so sample those edges densely.
seam = np.where(dom[edges[:, 0]] != dom[edges[:, 1]])[0]
edges = edges[np.concatenate([rng.choice(len(edges), 8000, replace=False), rng.choice(seam, min(22000, len(seam)), replace=False)])]
keep = np.unique(np.concatenate([edges.ravel()] + [rng.choice(np.where(m)[0], min(1500, m.sum()), replace=False) for m in (wing, torso, head, tail)]))
new = np.full(len(p), -1); new[keep] = np.arange(len(keep))
e = new[edges]; rest_len = np.linalg.norm(p[edges[:, 0]]-p[edges[:, 1]], axis=1)
q, qj, qw = p[keep], j[keep], w[keep]
W_, T_, Hd, Tl = wing[keep], torso[keep], head[keep], tail[keep]
paw = {s_: part(*[f'{n}' for n in ('hand_', 'toes_front', 'toe_front', 'claw_front')]) & (p[:, 0]*sg > 0) for s_, sg in (('L', 1), ('R', -1))}
extra = {k: rng.choice(np.where(m)[0], min(600, m.sum()), replace=False) for k, m in paw.items()}
keep = np.unique(np.concatenate([keep, *extra.values()])); new = np.full(len(p), -1); new[keep] = np.arange(len(keep))
e = new[edges]; q, qj, qw = p[keep], j[keep], w[keep]
W_, T_, Hd, Tl = wing[keep], torso[keep], head[keep], tail[keep]
PL, PR = paw['L'][keep], paw['R'][keep]
P4 = np.c_[q, np.ones(len(q))]
unit = scale                                   # metres of the source model per reference unit
snout = np.where(Hd)[0][np.argsort(q[Hd][:, 2])[-60:]]
tip = np.where(Tl)[0][np.argsort(q[Tl][:, 2])[:60]]

def skin(D):
    out_ = 0
    for k in range(4):
        out_ = out_ + qw[:, k:k+1]*np.einsum('nij,nj->ni', D[qj[:, k], :3], P4)
    return out_

# name: (start, low, high)
SPACE = dict(drop=(cfg['sleep']['drop'], .15, .30), turn=(55, 25, 95), neck=(110, 60, 150), head_turn=(95, 50, 140), look=(-105, -140, -40),
             tail=(-260, -330, -180), tail_up=(9, -5, 20), arm_pitch=(25, 5, 45), arm_out=(14, 4, 32), fore_pitch=(28, 5, 50), fore_out=(6, -6, 20),
             hand_pitch=(5, -10, 25), hand_out=(8, 0, 22), finger_pitch=(4, -6, 16), finger_fan=(14, 8, 24), finger_droop=(3, 0, 9),
             finger_out=(8, 0, 20), finger_wrap=(14, 0, 32), wing_face_up=(.45, .15, 1.1), wing_hug=(0, -.05, .05),
             front_z=(.19, .12, .32), front_x=(.01, -.04, .08), hind_z=(.095, .04, .18), paw_turn=(0, -12, 12),
             head_yaw=(0, -45, 45), head_roll=(0, -35, 35), body_roll=(0, -18, 18))
keys = list(SPACE); lo = np.array([SPACE[k][1] for k in keys], float); hi = np.array([SPACE[k][2] for k in keys], float)
base_sleep = dict(cfg['sleep'])

def measure(x):
    adult.cfg['sleep'] = {**base_sleep, **dict(zip(keys, map(float, x)))}
    s = skin(adult.pose('sleep', .25)); y = (s[:, 1]-ground)/unit; s2 = s/unit
    back = np.percentile(y[T_], 95); centre = s2[T_][:, [0, 2]].mean(0)
    radial = lambda m: np.linalg.norm(s2[m][:, [0, 2]]-centre, axis=1)
    Dh = adult.pose('sleep', .25)[idx['head'], :3, :3]; fwd, up = Dh @ [0, 0, 1.], Dh @ [0, 1., 0]
    stretch = np.linalg.norm(s[e[:, 0]]-s[e[:, 1]], axis=1)/np.maximum(rest_len, 1e-6)
    snout_c, tip_c = s2[snout].mean(0), s2[tip].mean(0)
    return dict(
        wing_high=np.maximum(0, y[W_]-back-.04).mean()*60+max(0, y[W_].max()-back-.12)*12,                      # wings lie on the back, not above it
        wing_wide=3*np.maximum(0, radial(W_)-np.percentile(radial(T_), 95)-.05).mean()*40+max(0, np.percentile(radial(W_), 98)-np.percentile(radial(T_), 95)-.12)*15,
        ring=abs(np.linalg.norm((snout_c-tip_c)[[0, 2]])-.06)*12,               # tail tip just in front of the snout
        chin=abs(np.percentile(y[Hd], 3)-.055)*40,                             # chin rests on the paws
        on_paws=max(0, min(np.linalg.norm((snout_c-s2[m].mean(0))[[0, 2]]) for m in (PL, PR))-.03)*30,   # cheek over a paw
        paw_gap=max(0, .11-np.linalg.norm((s2[PL].mean(0)-s2[PR].mean(0))[[0, 2]]))*30,      # side by side, not stacked
        paw_flat=(abs(np.percentile(y[PL], 3))+abs(np.percentile(y[PR], 3)))*30,
        belly=abs(np.percentile(y[T_], 4)-.008)*60,
        head_level=abs(fwd[1]+.12)*6,                                          # snout nearly flat, face readable
        head_tilt=abs(up[1]-.9)*5,                                             # a soft cheek tilt, never upside down
        under=np.maximum(0, -y).mean()*400+max(0, -y.min()-.008)*150,
        tail_low=np.maximum(0, np.percentile(y[Tl], 90)-.16)*8,
        stretch=(stretch > 2.5).mean()*900 + max(0, stretch.max()-3.5)*3)

def score(x): return sum(measure(x).values())

mean = np.array([SPACE[k][0] for k in keys], float); std = (hi-lo)*.25
# Seed from every species already solved; a folded wing found once usually transfers.
seeds = [mean]
for other in sorted((HERE/'species').glob('*_adult*.json')):
    sl = json.loads(other.read_text(encoding='utf8')).get('sleep', {})
    if 'wing_sweep' in sl: seeds.append(np.clip([sl.get(k, SPACE[k][0]) for k in keys], lo, hi))
seeds += list(lo + (hi-lo)*rng.random((600, len(keys))))
mean = np.array(min(seeds, key=score), float)
best, best_s = mean.copy(), score(mean)
print('start', round(best_s, 2), {k: round(float(v), 2) for k, v in measure(mean).items()}, flush=True)
# Wings first: they hang on the chest and do not move the rest of the body, so search them on their own.
wk = [i for i, k in enumerate(keys) if k.startswith(('wing_', 'arm_', 'fore_', 'hand_', 'finger_'))]
def wing_score(x):
    m = measure(x); return m['wing_high'] + m['wing_wide'] + m['stretch'] + m['under']
cand = np.repeat(best[None], 1500, 0); cand[:, wk] = lo[wk] + (hi-lo)[wk]*rng.random((1500, len(wk)))
cs = np.array([wing_score(x) for x in cand]); wm, ws = cand[cs.argsort()[:40]].mean(0), cand[cs.argsort()[:40]].std(0)
top = cand[cs.argmin()]
for it in range(60):
    pop = np.repeat(best[None], 64, 0); pop[:, wk] = np.clip(wm[wk] + ws[wk]*rng.standard_normal((64, len(wk))), lo[wk], hi[wk])
    sc = np.array([wing_score(x) for x in pop]); el = pop[sc.argsort()[:12]]
    wm, ws = el.mean(0), el.std(0) + (hi-lo)*.008
    if sc.min() < wing_score(top): top = pop[sc.argmin()]
if score(top) < best_s: best, best_s = top.copy(), score(top)
mean = best.copy(); std = (hi-lo)*.15
print('wings', round(float(best_s), 2), {k: round(float(v), 2) for k, v in measure(best).items()}, flush=True)
for it in range(iters):
    pop = np.clip(mean + std*rng.standard_normal((64, len(keys))), lo, hi)
    sc = np.array([score(x) for x in pop]); elite = pop[np.argsort(sc)[:10]]
    mean, std = elite.mean(0), elite.std(0) + (hi-lo)*.01
    if sc.min() < best_s: best, best_s = pop[sc.argmin()].copy(), sc.min()
    if it % 10 == 9: print(it+1, round(float(best_s), 2), flush=True)
print('end', {k: round(float(v), 2) for k, v in measure(best).items()})
path = HERE/'species'/f'{species}.json'
own = json.loads(path.read_text(encoding='utf8'))
own['sleep'] = {**own.get('sleep', {}), **{k: round(float(v), 3) for k, v in zip(keys, best)}}
path.write_text(json.dumps(own, indent=2), encoding='utf8')
