"""Sleep clip for a finished adult, built from its own proportions: belly on the floor, legs tucked, chin on the ground beside the
paws, tail wrapped to the snout and lying on the floor, wings in a tight Z fold along the flanks. Slow breathing (4 s loop).
usage: py adult_sleep.py <species> <in_game.glb> <out_game.glb> [key=value ...]      (keeps skeleton, weights and the other 11 clips)"""
import os, sys, json, pathlib
os.environ.setdefault('DRAGONPIPE_SPECIES', 'dragon_j_adult')
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent/'dragonpipe'))
import rigposes
from rigposes import Poser, rot, between, frame, quat, unit, X, Y, Z
from glbskin import GlbRig, qmat
from mh_common import read, write, add_acc, acc
from legs import Legs
from fold_solve import Solver
PAR = dict(spine_yaw=40, neck_yaw=128, head_yaw=146, jaw=-11, neck_pitch=1., head_pitch=6, head_roll=0, tail_yaw=222, tail_roll=0, tail_drop=28, fore_out=.03, fore_fwd=0., paw_in=10, hind_fwd=.10, hind_out=.05,
           knee_out=.45, wing_up=.12, wing_out=.16, wing_elbow=.32, wing_spread=.4, wing_start=8, wing_lean=.25, wing_yaw=-4, wing_follow=.3, wing_drop=0, thigh_sink=.08, sink=.004, chin=.0, tuck=0, paw_gap=.55, paw_back=.35, paw_yaw=.5, neck_arch=0, chin_on=.4, flat=0, hock_out=.08, hock_fwd=-.12, toe=14, knee_side=.3, knee_up=.7)      # flat=1: hind foot flat on the floor, hock low behind (legs.py); tuck=1: both front paws flat on the floor under the chin (chin height then comes from the paw thickness)
HATCH = dict(tuck=1, spine_yaw=15, neck_yaw=40, head_yaw=55, neck_arch=.6, head_pitch=26, paw_back=.15, sink=-.004, hind_out=.12)
ADULT = dict(flat=1, tuck=1, spine_yaw=15, neck_yaw=40, head_yaw=55, neck_arch=.6, head_pitch=26, paw_back=.15, sink=-.012)      # reference values on dragon_g_adult 2026-12-23
SPECIES = dict(dragon_j_adult=dict(jaw=-15), dragon_b_hatchling=dict(chin_on=.8, tail_drop=35, sink=-.11), dragon_j_hatchling=dict(chin_on=1.4, sink=-.07, jaw=-15, thigh_sink=.04, tail_drop=20), dragon_h_hatchling=dict(chin_on=1.3, sink=-.09), dragon_d_hatchling=dict(chin_on=1.5, sink=-.08, tail_drop=25, tail_roll=85),
               dragon_f_hatchling=dict(thigh_sink=.01, sink=-.05, chin_on=.8, tail_drop=20), dragon_g_hatchling_v3=dict(sink=-.03, jaw=-15), dragon_k_hatchling=dict(sink=-.03), dragon_i_hatchling=dict(sink=-.02), dragon_a_hatchling=dict(sink=-.02),
                dragon_b_adult_v3=dict(tail_drop=40, wing_lean=.02, hock_fwd=-.12, hock_out=.12, knee_up=.8, thigh_sink=.2), dragon_c_adult=dict(wing_drop=14), dragon_d_adult=dict(tail_roll=80, neck_arch=.3, wing_drop=12, wing_lean=-.02, wing_yaw=2), dragon_f_adult_v3=dict(wing_drop=4, jaw=-15),
               dragon_h_adult_v3=dict(wing_drop=14, wing_lean=.05), dragon_k_adult=dict(jaw=-13, wing_yaw=10, wing_drop=9, knee_out=.9, hind_out=.15), dragon_a_adult=dict(wing_yaw=6, wing_lean=-.05, wing_drop=5), dragon_e_adult_v3=dict(wing_drop=6, jaw=-15), dragon_i_adult=dict(tail_roll=85, tail_drop=40, wing_elbow=.5, wing_spread=.5, wing_start=14, wing_up=.25))


class Sleeper(Poser):
    def __init__(s, G, par):
        super().__init__(G); s.o = par; m = next(v for k, v in G.meshes.items() if k.endswith('_Proxy'))
        s.P, s.J, s.Wt = m['P'], m['J'], m['W']; dom = s.J[np.arange(len(s.P)), s.Wt.argmax(1)]; s.dom = dom
        s.ground = s.H[s.ix['root'], 1]; s.sp1 = max(n for n in s.n if n.startswith('spine_')); grp = lambda *p: np.isin(dom, [i for i, n in enumerate(s.n) if n.startswith(p)])
        hz = lambda n: s.H[s.ix[n], 2]; mid = (hz('pelvis')+hz(s.sp1))/2
        strip = (np.abs(s.P[:, 0]) < .6*s.H[s.ix['thigh_L'], 0]) & (s.P[:, 1] < s.H[s.ix['pelvis'], 1]+.02) & ~grp('forearm', 'hand', 'toe', 'claw', 'shin', 'foot', 'ball', 'wing', 'tail', 'head', 'jaw', 'neck_03', 'neck_04', 'neck_05', 'neck_06', 'ear', 'horn')
        s.back = np.flatnonzero(strip & (s.P[:, 2] > hz('pelvis')-.02) & (s.P[:, 2] <= mid)); s.front = np.flatnonzero(strip & (s.P[:, 2] > mid) & (s.P[:, 2] < hz('upperarm_L')+.03))      # underside by place, not by bone: thigh and shoulder bones own much of the belly
        s.thigh = np.flatnonzero(grp('thigh')); s.wv = np.flatnonzero(grp('wing_')); s.arm = np.flatnonzero(grp('upperarm', 'forearm')); s.lift = dict(wing=0., elbow=.12); s.front = np.flatnonzero(grp('spine_04', 'spine_05', 'chest', 'neckbase', 'clavicle', 'neck_01')); s.head = np.flatnonzero(grp('head', 'jaw', 'lip', 'cheek', 'nostril')); s.size = float(np.ptp(s.P, axis=0).max())
        s.tail = sorted(n for n in s.n if n.startswith('tail_')); s.unit = s.H[s.ix['pelvis'], 1]-s.ground
        if len(s.back) < 50: tb = np.isin(s.J, [i for i, n in enumerate(s.n) if n.startswith(('pelvis', 'spine_01', 'belly'))]); v = np.flatnonzero((s.Wt*tb).sum(1) > .3); s.back = v[s.P[v, 1] < np.percentile(s.P[v, 1], 40)]
        s.trad = []
        for n in s.tail:                                                  # how far each tail segment reaches below its bone once it lies on its side
            v = s.P[dom == s.ix[n]]; d = v-s.H[s.ix[n]] if len(v) else np.zeros((1, 3)); r = np.radians(par['tail_roll']*(max(0, s.tail.index(n)-5)/8))
            s.trad.append(float(-np.percentile(d[:, 1]*np.cos(r)-np.abs(d[:, 0])*0-np.sin(r)*d[:, 0], 1)) if len(v) else .01)
        keep = dict(rigposes.WING); o = par
        rigposes.WING['folded'] = ((o['wing_out'], o['wing_up'], -.97), (-o['wing_lean'], 1, 0), (.06, 0, -1), o['wing_elbow'], o['wing_spread'], o['wing_start'])
        F = s.poses()['folded']; rigposes.WING.update(keep); s.fold = np.einsum('nij,nkj->nik', F[:, :3, :3], s.rest[:, :3, :3])
        s.paw = None; h = {q: s.P[grp('hand_'+q, 'toe_f', 'claw_f', 'finger_', 'front_toe') & (s.P[:, 0]*sg > 0)] for q, sg in (('L', 1), ('R', -1))}['L']; hb = s.H[s.ix['hand_L']]; s.hw = float(np.ptp(np.percentile(h[:, 0], [3, 97]))); s.hl = float(np.percentile(h[:, 2], 97)-hb[2]); s.hh = float(np.percentile(h[h[:, 2] > hb[2]+.3*s.hl][:, 1], 90)-s.ground)
        if par['tuck']: par['chin'] = s.hh*par['chin_on']; s.front = np.flatnonzero(grp('spine_02' if s.sp1 == 'spine_03' else 'spine_03', 'spine_03', 'spine_04', 'spine_05', 'chest', 'neckbase', 'clavicle', 'neck_01'))
        s.wx = None; s.legs3 = Legs(s, s.clip('idle', 0), m) if par['flat'] else None; s.L0 = np.stack([np.linalg.inv(s.rest[p]) @ s.rest[i] if p >= 0 else s.rest[i] for i, p in enumerate(s.par)])
        S = G._sample('blink', .18); s.lid = {}
        for i, n in enumerate(s.n):
            if n.startswith('eyelid'):
                h = s.rest[s.par[i]][:3, :3]; s.lid[n] = h @ qmat(S[(G.joints[i], 'rotation')]) @ s.rest[i, :3, :3].T        # delta in head space

    def legs(s, side, sg, hip, l, target, pole):
        d = target-hip; D = np.linalg.norm(d); u = d/D; l1, l2 = l; r = min(D, (l1+l2)*.999); a = (l1*l1-l2*l2+r*r)/(2*r); p = pole-u*(pole @ u)
        return hip+u*a+unit(p)*np.sqrt(max(0, l1*l1-a*a))

    def solve_pose(s, drop, pitch, neck, b=None):
        o, H, ix = s.o, s.H, s.ix; b = b or {}; n = len(s.n); A = np.zeros((n, 3, 3)); Q = np.zeros((n, 3)); U = s.unit; g = s.ground; fixed = {}
        spine = [k for k in s.n if k.startswith('spine_')]; nk = [f'neck_{k:02}' for k in range(1, 7)]
        np_ = np.minimum(np.array([8, 34, 64, 82, 68, 38])*neck, [45, 80, 102, 108, 95, 62])+o['neck_arch']*np.array([-75, -55, -20, 15, 20, 5])+b.get('neck', 0); ny = o['spine_yaw']+(o['neck_yaw']-o['spine_yaw'])*np.array([.08, .24, .44, .66, .85, 1.])
        for i, name in enumerate(s.n):
            p = s.par[i]; a = A[p] if p >= 0 else np.eye(3); q = H[i].copy() if p < 0 else Q[p]+A[p] @ (H[i]-H[p])
            if name == 'pelvis': q[1] -= drop; q[2] += 0; a = rot(X, pitch+b.get('pelvis', 0))
            elif name in spine: k = (spine.index(name)+1)/len(spine); a = rot(Y, o['spine_yaw']*k) @ rot(X, pitch-b.get('chest', 0)*k)
            elif name in nk: k = nk.index(name); a = rot(Y, ny[k]) @ rot(X, np_[k])
            elif name == 'head': a = rot(Y, o['head_yaw']) @ rot(X, o['head_pitch']+b.get('head', 0)) @ rot(Z, o['head_roll'])
            elif name == 'jaw': a = a @ rot(X, o['jaw'])
            elif name in s.lid: a = a @ s.lid[name]
            elif name == 'chest_breath': q = q+a @ np.array([0, -.010, .010])*U*b.get('breath', 0)
            elif name == 'belly_breath': q = q+a @ np.array([0, .004, 0])*U*b.get('breath', 0)
            elif name in s.tail:
                k = s.tail.index(name); t = (k+1)/len(s.tail); yaw = -(o['tail_yaw']*t**1.15+b.get('tail', 0)*t*t); d0 = unit(H[ix[s.tail[k+1]]]-H[i]) if k+1 < len(s.tail) else unit(H[i]-H[ix[s.tail[k-1]]])
                ln = np.linalg.norm(H[ix[s.tail[k+1]]]-H[i]) if k+1 < len(s.tail) else .05; want = g+s.trad[min(k+1, len(s.tail)-1)]; dy = np.clip((want-q[1])/ln, -np.sin(np.radians(o['tail_drop'])), .5)
                f = rot(Y, yaw) @ np.array([0, 0, -1.]); d = f*np.sqrt(1-dy*dy)+np.array([0, dy, 0]); R0 = rot(Y, yaw); a = between(R0 @ d0, d) @ R0
                a = rot(d, o['tail_roll']*max(0, k-5)/8) @ a
            elif name in s.sides:
                kind, sd, sg = s.sides[name]
                if kind == 'fore' and s.paw:
                    e, w = ix['forearm_'+sd], ix['hand_'+sd]; l1, l2 = np.linalg.norm(H[e]-H[i]), np.linalg.norm(H[w]-H[e]); T, py = s.paw[sd]; back = rot(Y, o['spine_yaw']*.8) @ np.array([sg*.55, .35, -1.]); E = s.legs(sd, sg, q, (l1, l2), T, back); dr = unit(T-E)
                    fixed[e] = (E, between(H[w]-H[e], T-E)); fixed[w] = (E+dr*l2, rot(Y, py)); a = between(H[e]-H[i], E-q)
                elif kind == 'fore':
                    e, w = ix['forearm_'+sd], ix['hand_'+sd]; l1, l2 = np.linalg.norm(H[e]-H[i]), np.linalg.norm(H[w]-H[e]); yaw = rot(Y, o['spine_yaw']*.8)
                    ey = g+s.lift['elbow']*U; dy = np.clip(q[1]-ey, -.95*l1, .95*l1); fl = np.sqrt(max(l1*l1-dy*dy, 0)); E = q+yaw @ np.array([sg*fl*.25, 0, -fl*.968]); E[1] = q[1]-dy
                    wy = H[w, 1]; h = np.clip(wy-E[1], -l2, l2)*.999; Wr = E+yaw @ np.array([-sg*o['fore_out'], 0, 1.])/np.hypot(1, o['fore_out'])*np.sqrt(l2*l2-h*h); Wr[1] = E[1]+h
                    fixed[e] = (E, between(H[w]-H[e], Wr-E)); fixed[w] = (Wr, rot(Y, o['spine_yaw']*.8-sg*o['paw_in'])); a = between(H[e]-H[i], E-q)
                else:
                    e, w = ix['shin_'+sd], ix['foot_'+sd]; l1, l2 = np.linalg.norm(H[e]-H[i]), np.linalg.norm(H[w]-H[e]); F = np.array([q[0]+sg*o['hind_out']*U, H[w, 1], q[2]+o['hind_fwd']*U])
                    K = s.legs(sd, sg, q, (l1, l2), F, np.array([sg*o['knee_out'], .25, 1.])); dr = unit(F-K); fixed[e] = (K, between(H[w]-H[e], F-K)); fixed[w] = (K+dr*l2, rot(Y, sg*12.)); a = between(H[e]-H[i], K-q)
            if i in fixed: q, a = fixed[i]
            if name.startswith('wing_') and not name.startswith(('wing_scapula', 'wing_root')):
                sg = 1 if name.endswith('_L') else -1; a = rot(Y, o['spine_yaw']*o['wing_follow']-sg*o['wing_yaw']) @ rot(X, pitch+s.lift['wing']-o['wing_drop']+b.get('wing', 0)) @ s.fold[i]
            A[i], Q[i] = a, q
        W = np.tile(np.eye(4), (n, 1, 1)); W[:, :3, :3] = np.einsum('nij,njk->nik', A, s.rest[:, :3, :3]); W[:, :3, 3] = Q
        if s.legs3:
            for q, sg in (('L', 1), ('R', -1)):
                s.legs3.hind(W, q, 0., o['hock_out'], o['hock_fwd'], o['toe'], (o['knee_side'], o['knee_up'], 1.)); a, e, h = (ix[x+q] for x in ('upperarm_', 'forearm_', 'hand_')); d = W[e, :3, 3]-W[a, :3, 3]; s.legs3.bones(W, 'upperarm_'+q, 'forearm_'+q, W[e, :3, 3].copy(), W[h, :3, 3].copy(), d)
            s.legs3.follow(W, s.L0)
        return s.wings.F.put(W, s.wx) if s.wx else W

    @property
    def sides(s):
        return {f'upperarm_{q}': ('fore', q, m) for q, m in (('L', 1), ('R', -1))} | {f'thigh_{q}': ('hind', q, m) for q, m in (('L', 1), ('R', -1))}

    def skin(s, W, v):
        S = W @ s.G.ibm; M = sum(s.Wt[v, k, None, None]*S[s.J[v, k]] for k in range(4)); return np.einsum('vij,vj->vi', M[:, :3, :3], s.P[v])+M[:, :3, 3]

    def tuck(s, W):
        """paw targets under the muzzle of pose W; hands keep their standing orientation (flat), only turned about the vertical"""
        o = s.o; q = s.skin(W, s.head); y = np.radians(o['head_yaw']); fw = np.array([np.sin(y), 0, np.cos(y)]); u = q @ fw; m = q[u > np.percentile(u, 55)].mean(0)-fw*0; py = o['spine_yaw']*.8+(o['head_yaw']-o['spine_yaw']*.8)*o['paw_yaw']; y = np.radians(py); pf = np.array([np.sin(y), 0, np.cos(y)]); sd = np.array([pf[2], 0, -pf[0]]); c = m-pf*s.hl*(1-o['paw_back']); hy = s.H[s.ix['hand_L'], 1]
        s.paw = {k: ((c+sd*sg*s.hw*o['paw_gap'])*[1, 0, 1]+[0, hy, 0], py-sg*o['paw_in']) for k, sg in (('L', 1), ('R', -1))}
        for k in 'LR':                                                    # never overstretch an arm: pull the paw back along the floor until it is reachable
            a = W[s.ix['upperarm_'+k], :3, 3]; l = np.linalg.norm(s.H[s.ix['forearm_'+k]]-s.H[s.ix['upperarm_'+k]])+np.linalg.norm(s.H[s.ix['hand_'+k]]-s.H[s.ix['forearm_'+k]]); T, y = s.paw[k]; h = (T-a)*[1, 0, 1]; r = np.sqrt(max((.97*l)**2-(T[1]-a[1])**2, 0)); d = np.linalg.norm(h)
            if d > r: s.paw[k] = (np.array([a[0], T[1], a[2]])+h*r/d, y)
        s.reach = [round(float(np.linalg.norm(s.paw[k][0]-W[s.ix['upperarm_'+k], :3, 3])/sum(np.linalg.norm(s.H[s.ix[b+k]]-s.H[s.ix[a+k]]) for a, b in (('upperarm_', 'forearm_'), ('forearm_', 'hand_')))), 2) for k in 'LR']

    def fit(s):
        drop, pitch, neck = s.unit*.55, 0., 1.; fr, bk = s.front, s.back; L = s.H[s.ix[s.sp1], 2]-s.H[s.ix['pelvis'], 2]
        best = (9e9,)
        for it in range(140 if s.o['tuck'] else 60):
            W = s.solve_pose(drop, pitch, neck)
            if s.o['tuck']: s.tuck(W); W = s.solve_pose(drop, pitch, neck)
            f, k = [np.percentile(s.skin(W, v)[:, 1], q)-s.ground+s.o['sink'] for v, q in ((fr, 1.5), (bk, 1.5))]; h = s.skin(W, s.head)[:, 1].min()-s.ground-s.o['chin']
            w, e = [np.percentile(s.skin(W, v)[:, 1], 1)-s.ground-c for v, c in ((s.wv, .04*s.unit), (s.arm, 0))]
            k = min(k, np.percentile(s.skin(W, s.thigh)[:, 1], 10)-s.ground+.14*s.unit); bad = 2*abs(k)+2*abs(f)+abs(h)+max(0, -w)+max(0, -e)
            if bad < best[0] and (it > 5 or not s.o['tuck']): best = (bad, drop, pitch, neck, dict(s.lift), s.paw)
            drop += float(np.clip(.4*k, -.05*s.unit, .05*s.unit)); pitch = float(np.clip(pitch+.4*np.degrees((f-k)/L), -17, 17)); neck = float(np.clip(neck+.5*h/s.unit, -.8 if s.o['tuck'] else .5, 2.2))
            s.lift['wing'] = float(np.clip(s.lift['wing']-40*w/s.unit, 0, 45)); s.lift['elbow'] = float(np.clip(s.lift['elbow']-.5*e/s.unit, .05, .5))
        if s.o['tuck']:                                                   # the stepwise fit can stall when the head is heavy: polish it (floor contact of belly, chest, thighs, chin)
            from scipy.optimize import minimize
            low = lambda W, v, q: np.percentile(s.skin(W, v)[:, 1], q)-s.ground
            def cost(x):
                W = s.solve_pose(x[0]*s.unit, x[1], x[2]); s.tuck(W); W = s.solve_pose(x[0]*s.unit, x[1], x[2]); b, f, t, h, a = low(W, s.back, 1.5), low(W, s.front, 1.5), low(W, s.thigh, 4), low(W, s.head, 0)-s.o['chin'], low(W, s.arm, 2); c = -s.o['sink']
                return (abs(min(b, t+s.o['thigh_sink']*s.unit)-c)+abs(f-c)+1.5*abs(h)+max(0, -a)+.0004*s.unit*max(0, abs(x[1])-12)**2)/s.unit
            arch, got = s.o['neck_arch'], []
            for k in (1, .7, .4, .1):                                      # a neck that is arched too much keeps chin or chest off the floor: flatten it until both rest
                s.o['neck_arch'] = arch*k; r = min((minimize(cost, x0, method='Nelder-Mead', options=dict(maxiter=140, initial_simplex=[x0, *(np.array(x0)+np.diag([.1, 5, .3]))])) for x0 in ([best[1]/s.unit, np.clip(best[2], -8, 8), best[3]], [.55, 0, .6])), key=lambda r: r.fun); got.append((r.fun, k, r))
                if r.fun < .035: break
            _, k, r = min(got, key=lambda q: q[0]); s.o['neck_arch'] = arch*k; print('fit', round(float(r.fun), 3), 'neck arch', round(arch*k, 2), end=' ')
            drop, pitch, neck = r.x[0]*s.unit, r.x[1], r.x[2]; s.tuck(s.solve_pose(drop, pitch, neck)); best = (0, drop, pitch, neck, best[4], s.paw)
        _, drop, pitch, neck, s.lift, s.paw = best; W = s.solve_pose(drop, pitch, neck); f, k = [np.percentile(s.skin(W, v)[:, 1], 1.5)-s.ground for v in (fr, bk)]; h = s.skin(W, s.head)[:, 1].min()-s.ground
        print({q: round(v, 2) for q, v in s.lift.items()}, 'paw reach', getattr(s, 'reach', None), end=' ')
        print('drop', round(drop/s.unit, 2), 'pitch', round(pitch, 1), 'neck', round(neck, 2), 'chin gap mm', round(h*1000, 1), 'belly', round(k*1000, 1), 'chest', round(f*1000, 1)); return drop, pitch, neck


def clip(s, base, n=121):
    out = []
    for f in range(n):
        ph = 2*np.pi*f/(n-1); br = lambda d: np.sin(ph-d+.35*np.sin(ph-d))        # quick inhale, long exhale; neck, head and wings follow late
        out.append(s.solve_pose(base[0]-.004*s.unit*br(0), base[1], base[2], dict(breath=br(0), chest=.8*br(.1), neck=.5*br(.5), head=.6*br(.8), wing=1.1*br(.6), tail=2.5*np.sin(ph-1.2))))
    return np.stack(out)


def store(path, dst, s, W, extras=None):
    g, b = read(path); g['asset'].update(dict(extras=extras) if extras else {}); b = bytearray(b); G = s.G; a = next(x for x in g['animations'] if x['name'] == 'sleep'); par = np.array(s.par)
    loc = W.copy(); inv = np.linalg.inv(W); ks = par >= 0; loc[:, ks] = inv[:, par[ks]] @ W[:, ks]
    n = len(W); have = {(c['target']['node'], c['target']['path']): a['samplers'][c['sampler']] for c in a['channels']}; tin = a['samplers'][0]['input']; assert g['accessors'][tin]['count'] == n
    for i, j in enumerate(G.joints):
        q = np.array([quat(m) for m in loc[:, i, :3, :3]], np.float32)
        for k in range(1, n):
            if q[k] @ q[k-1] < 0: q[k] *= -1
        rt = np.array(g['nodes'][j].get('translation', [0, 0, 0])); t = loc[:, i, :3, 3].astype(np.float32)
        for pa, v, ty in (('rotation', q, 'VEC4'), ('translation', t, 'VEC3')):
            if (j, pa) in have:
                ac = g['accessors'][have[j, pa]['output']]; o = g['bufferViews'][ac['bufferView']].get('byteOffset', 0)+ac.get('byteOffset', 0); assert ac['count'] == n; b[o:o+v.nbytes] = v.tobytes()
            elif pa == 'rotation' or np.abs(v-rt).max() > 1e-5:
                a['channels'].append(dict(sampler=len(a['samplers']), target=dict(node=j, path=pa))); a['samplers'].append(dict(input=tin, output=add_acc(g, b, v, 5126, ty, target=None), interpolation='LINEAR'))
    g['buffers'] = [dict(byteLength=len(b))]; write(dst, g, b)


if __name__ == '__main__':
    sp, src, dst = sys.argv[1:4]; o = {**PAR, **(HATCH if 'hatchling' in sp else ADULT), **SPECIES.get(sp, {}), **{k: float(v) for k, v in (x.split('=') for x in sys.argv[4:])}}
    G = GlbRig(src); s = Sleeper(G, o); base = s.fit(); fx = G.g['asset'].get('extras', {})
    if 'fold' in fx:                                                      # closed wings: the idle fold, fitted to the lying body, the round tail and the floor
        s.wings = Solver(G, [s.solve_pose(*base)], s.ground+.004*s.size); x = s.wings.search(fx['fold'], 160, True)[1]; s.wx = s.wings.F.local(x); fx['fold_sleep'] = x.tolist(); print('sleep fold', x.round(2).tolist(), s.wings.terms(x).round(2).tolist())
    a = G.anims['sleep']; W = clip(s, base, len(G._cacc(a['samplers'][0]['input']))); store(src, dst, s, W, fx)
    v = np.arange(len(s.P)); y = np.array([s.skin(W[f], v)[:, 1].min() for f in (0, 30, 60, 90)])-s.ground; q = s.skin(W[0], v); low = q[:, 1] < s.ground-.01
    print(sp, 'lowest mm', (y*1000).round(1).tolist(), 'under floor', {s.n[k]: int(c) for k, c in zip(*np.unique(s.dom[low], return_counts=True)) if c > 15})





