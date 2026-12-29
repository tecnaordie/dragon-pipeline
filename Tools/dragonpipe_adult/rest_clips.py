"""Resting clips for a finished adult: sit_down, sit (loop), lie_down, lie (loop), wake. Game slots: SitDown, Sit, LieDown, Lie, Wake.
Four key poses in a row: idle frame 0 (0), sitting (1), lying awake (2), sleep frame 0 (3). Every clip moves along that row, each body part with its own
delay (hips first, then neck, tail and wings). Paws are held by two-bone IK: a paw is either planted or in a lifted step, it never slides.
Hind feet are held at the ball: the heel comes down to the floor as the hips sink (legs.py). Wings stay closed the whole time (fold_solve.py, run it first).
usage: py rest_clips.py <species> <in_game.glb> <out_game.glb> [key=value ...]        (adds the clips, everything else stays)"""
import os, sys, pathlib
os.environ.setdefault('DRAGONPIPE_SPECIES', 'dragon_j_adult')
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent/'dragonpipe')]
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation as Q
from rigposes import Poser, rot, between, unit, skin, X, Y, Z
from glbskin import GlbRig
from mh_common import read, write, add_acc
from more_clips import kf, bump, part
from adult_eyes import compact
from legs import Legs, limb, LEGS
from fold_solve import Solver
import wing_hits
TAU, FPS, S = 2*np.pi, 30., np.sin
PAR = dict(pitch=58, hock_out=.10, hock_fwd=-.06, toe=14, knee_side=.35, knee_up=.45, tail_sit=110, neck_lie=16, yaw_lie=12, rump=.0)



def slerp(A, B, k): return A @ part(A.T @ B, k)
def ease(x): x = np.clip(x, 0, 1); return x*x*x*(x*(6*x-15)+10)


class Rest(Poser):
    def __init__(s, G, o):
        super().__init__(G); s.o = o; s.g0 = s.H[s.ix['root'], 1]; s.U = s.H[s.ix['pelvis'], 1]-s.g0; s.m = next(v for k, v in G.meshes.items() if k.endswith('LOD2')); s.size = float(np.ptp(s.m['P'], axis=0).max())
        s.dom = s.m['J'][np.arange(len(s.m['P'])), s.m['W'].argmax(1)]; grp = lambda *p: np.array([n.startswith(p) for n in s.n])[s.dom]; s.cut = lambda v: {k: s.m[k][v] for k in 'PJW'}
        s.torso = s.cut(~grp('tail', 'wing', 'foot', 'toe', 'claw', 'hand', 'ball', 'upperarm', 'forearm', 'shin', 'thigh', 'head', 'jaw', 'lip', 'tongue', 'ear', 'horn', 'eye', 'brow', 'cheek', 'nostril', 'neck', 'hip_c', 'shoulder_c')); s.thigh = s.cut(grp('thigh', 'hip_c')); s.rump = s.cut(grp('pelvis', 'spine_01', 'spine_02', 'belly', 'tail_01'))
        s.sp, s.nk, s.tl = (sorted(n for n in s.n if n.startswith(p) and n[-1].isdigit()) for p in ('spine_', 'neck_', 'tail_')); s.world = np.array([n in s.nk or n == 'head' or n in s.tl for n in s.n])
        s.eyes = np.array([n.startswith('eye') for n in s.n]); s.closed = np.array([n.startswith('wing_') for n in s.n]); s.fx = G.g['asset'].get('extras', {})
        s.trad = np.zeros(len(s.n))                                        # tail thickness below its bones
        for n in s.tl: v = s.m['P'][s.dom == s.ix[n]]; s.trad[s.ix[n]] = max(.004*s.size, s.H[s.ix[n], 1]-np.percentile(v[:, 1], 4)) if len(v) > 5 else .008*s.size
        I, Sl = s.clip('idle', 0), s.clip('sleep', 0); s.L3 = Legs(s, I, s.m); s.key = [I, None, None, Sl]; s.key[2] = s.lying(I, Sl); s.key[1] = s.sitting(I, Sl); s.loc = [s.local(W) for W in s.key]
        s.bend = {a: [limb(s.ix, W, a, b, c) for W in s.key] for a, b, c, _ in LEGS}
        s.turn = {a: [] for a in s.bend}                                   # which way round a joint travels is settled once per leg; nearly opposite sides go round the outside
        for a, *_, sg in LEGS:
            for k in range(3):
                h0, g, w = s.swing(a, k, unit(s.bend[a][k][0]+s.bend[a][k+1][0])); s.turn[a].append(w-2*np.pi*np.sign(w) if abs(w) > 2.1 and sg*(np.cos(w/2)*h0+np.sin(w/2)*g)[0] < 0 else w)
        s.floor = min(0., min(s.low(W, s.torso) for W in s.key)); s.tmin = np.minimum(s.g0+s.trad, np.min([W[:, 1, 3] for W in s.key], 0))

    def low(s, W, part, p=1.): return float(np.percentile(skin(part, W @ s.G.ibm)[:, 1], p))-s.g0
    def local(s, W): return np.stack([np.linalg.inv(W[p]) @ W[i] if p >= 0 else W[i] for i, p in enumerate(s.par)])
    def delta(s, W): return W[:, :3, :3] @ s.rest[:, :3, :3].transpose(0, 2, 1)

    def fk(s, L, R=None, sel=()):
        """world matrices from local ones; bones in sel take the world rotation R instead, their place still comes from the parent"""
        W = np.zeros_like(L)
        for i, p in enumerate(s.par):
            W[i] = W[p] @ L[i] if p >= 0 else L[i]
            if len(sel) and sel[i]: W[i, :3, :3] = R[i]
        return W

    def swing(s, a, k, u):
        """bend side of key k seen along u, the direction across it, and the turn to the side of key k+1"""
        u0, h0, *_ = s.bend[a][k]; u1, h1, *_ = s.bend[a][k+1]; h0 = unit(between(u0, u) @ h0); h1 = unit(between(u1, u) @ h1); g = np.cross(u, h0); return h0, g, np.arctan2(h1 @ g, h1 @ h0)

    def paws(s, W, L, goal, place):
        """two-bone IK; goal {hand: (place, rotation), foot: (place of the ball, rotation of the ball, rotation of the foot)}. Bend sides run from key to key, so a knee can not flip over. Returns how far a paw is out of reach"""
        off = 0.
        for a, b, c, sg in LEGS:
            T, Re, *foot = goal[c]; v = place[a]; k0 = min(int(v), 2); ball = s.ix['ball_'+c[-1]]
            if foot: Rb, Re = Re, foot[0]; T = T-Re @ L[ball, :3, 3]
            q = W[s.ix[a], :3, 3]; h0, g, w = s.swing(a, k0, unit(T-q)); w += 2*np.pi*np.round((s.turn[a][k0]-w)/2/np.pi); w *= v-k0; off = max(off, s.L3.solve(W, a, b, c, T, np.cos(w)*h0+np.sin(w)*g)[1]); W[s.ix[c], :3, :3] = Re
            if foot: W[ball] = W[s.ix[c]] @ L[ball]; W[ball, :3, :3] = Rb
        s.L3.follow(W, L); return off

    def lying(s, I, Sl):
        """the sleeping body with the head up and the eyes open"""
        W = Sl.copy(); L = s.local(Sl); LI = s.local(I); A = s.delta(I); R = Sl[:, :3, :3].copy(); y = s.o['yaw_lie']; ch = s.delta(Sl)[s.ix[s.sp[-1]]]; y0 = np.degrees(np.arctan2(ch[0, 2], ch[2, 2]))
        for k, n in enumerate([*s.nk, 'head']):
            i = s.ix[n]; c = (k+1)/len(s.nk); R[i] = rot(Y, y0+(y-y0)*min(c, 1)) @ rot(X, s.o['neck_lie']*np.sin(np.pi*min(c, 1)*.8)*(n != 'head')) @ A[i] @ s.rest[i, :3, :3]
        for i, n in enumerate(s.n):
            if n.startswith(('jaw', 'eye', 'tongue', 'lip', 'brow', 'cheek', 'nostril', 'ear', 'horn')): L[i] = LI[i]
        return s.fk(L, R, s.world)

    def sitting(s, I, Sl):
        """rump on the floor, front legs straight under the shoulders; hip height, place and body pitch are solved from the model's own proportions"""
        o, ix, U = s.o, s.ix, s.U; LI = s.local(I); A = s.delta(I); As = s.delta(Sl); p = ix['pelvis']; sh = (I[ix['upperarm_L'], :3, 3]+I[ix['upperarm_R'], :3, 3])/2
        def body(v):
            th, dy, dz = v; L = LI.copy(); L[p, :3, 3] += np.array([0, dy*U, dz*U]) @ np.linalg.inv(I[s.par[p]][:3, :3]).T if s.par[p] >= 0 else 0; L[p, :3, :3] = np.linalg.inv(I[s.par[p]][:3, :3]) @ rot(X, -th) @ I[p, :3, :3]
            for n in s.sp: L[ix[n], :3, :3] = L[ix[n], :3, :3] @ (s.rest[ix[n], :3, :3].T @ rot(X, .25*th/len(s.sp)) @ s.rest[ix[n], :3, :3])
            R = I[:, :3, :3].copy(); lead = np.cumsum([0]+[1]*(len(s.nk)))/len(s.nk)
            for k, n in enumerate(s.nk): R[ix[n]] = rot(X, -.75*th*(1-lead[k+1])**1.5) @ R[ix[n]]
            W = s.fk(L, R, s.world); q = W[p, :3, 3]                        # tail: laid on the floor in a loose curve
            for k, n in enumerate(s.tl):
                i = ix[n]; pa = s.par[i]; nx = s.H[ix[s.tl[k+1]]]-s.H[i] if k+1 < len(s.tl) else s.H[i]-s.H[pa]; ln = np.linalg.norm(nx); W[i] = W[pa] @ L[i]; yaw = -o['tail_sit']*((k+1)/len(s.tl))**1.6; a = rot(Y, yaw); want = s.g0+s.trad[ix[s.tl[min(k+1, len(s.tl)-1)]]]-W[i, 1, 3]; y = np.clip(want, -.62*ln, .75*ln); f = a @ np.array([0, 0, -1.]); W[i, :3, :3] = between(a @ unit(nx), f*np.sqrt(ln*ln-y*y)+Y*y) @ a @ s.rest[i, :3, :3]
            for q in 'LR': s.L3.hind(W, q, 0., o['hock_out'], o['hock_fwd'], o['toe'], (o['knee_side'], o['knee_up'], 1.))
            s.L3.follow(W, L); return W, L
        def err(v):
            W, _ = body(v); a = (W[ix['upperarm_L'], :3, 3]+W[ix['upperarm_R'], :3, 3])/2; return [min(s.low(W, s.rump, .5)+.007*s.size-o['rump']*U, s.low(W, s.thigh, 4)+.04*U)/U, .6*(a[1]-sh[1]+.02*U)/U, .6*(a[2]-sh[2]+.05*U)/U, .02*max(0, v[0]-o['pitch'])]
        r = least_squares(err, [25, -.5, 0], bounds=([5, -1, -1], [60, 0, 1]), x_scale=[20, .3, .3], diff_step=1e-3); s.sit = r.x; W, L = body(r.x)
        for q in 'LR':
            u0, h0, *_ = s.L3.ref['upperarm_'+q]; h = I[ix['hand_'+q]]; s.L3.front(W, q, h[:3, 3], h[:3, :3], between(u0, h[:3, 3]-W[ix['upperarm_'+q], :3, 3]) @ h0)
        s.L3.follow(W, L); return W

    # ---- one frame
    def frame(s, u, paw, ex, up=0.):
        """u(channel, share 0..1 along the chain) = place on the row of keys, paw {end bone: (place on the row, lift)}, ex = small extra motion"""
        n = len(s.n); L = np.zeros((n, 4, 4)); L[:, 3, 3] = 1; R = np.zeros((n, 3, 3)); c = np.zeros(n)
        for i, nm in enumerate(s.n):
            if nm in s.nk or nm == 'head': ch, x = 'neck', (s.nk.index(nm)+1)/len(s.nk) if nm != 'head' else 1.15
            elif nm in s.tl: ch, x = 'tail', (s.tl.index(nm)+1)/len(s.tl)
            elif nm.startswith('wing'): ch, x = 'wing', dict(upperarm=0, forearm=.3, hand=.55).get(nm.split('_')[1], 0 if nm.startswith(('wing_scapula', 'wing_root')) else .9)
            elif nm.startswith(('jaw', 'tongue', 'lip', 'ear', 'horn', 'brow', 'cheek', 'nostril', 'eye')): ch, x = 'neck', 1.3
            elif nm == 'pelvis' or nm.startswith(('thigh', 'shin', 'foot', 'ball', 'toe_h', 'claw_h', 'hip')): ch, x = 'hip', 0.
            else: ch, x = 'chest', 0.
            v = float(np.clip(u(ch, x), 0, 3)); a = min(int(v), 2); f = v-a; A, B = s.loc[a][i], s.loc[a+1][i]; L[i, :3, 3] = A[:3, 3]*(1-f)+B[:3, 3]*f
            if s.eyes[i]:                                                 # lids: idle = open, sleep = shut (turn, size and place together)
                k = float(np.clip(ex.get('lids', 0.), 0, 1)); A, B = s.loc[0][i], s.loc[3][i]; sa, sb = (np.linalg.norm(m[:3, :3], axis=0) for m in (A, B)); L[i, :3, 3] = A[:3, 3]*(1-k)+B[:3, 3]*k; L[i, :3, :3] = slerp(A[:3, :3]/sa, B[:3, :3]/sb, k)*(sa*(1-k)+sb*k)
            else: L[i, :3, :3] = slerp(A[:3, :3], B[:3, :3], f)
            if s.world[i]: R[i] = slerp(s.key[a][i, :3, :3], s.key[a+1][i, :3, :3], f)
            br = ex.get('breath', 0.)
            if nm == 'chest_breath': L[i, :3, 3] += s.rest[s.par[i], :3, :3].T @ np.array([0, -.011, .011])*s.U*br
            if nm == 'belly_breath': L[i, :3, 3] += s.rest[s.par[i], :3, :3].T @ np.array([0, -.004, 0])*s.U*br
            if nm in ex.get('turn', {}): L[i, :3, :3] = L[i, :3, :3] @ (s.rest[i, :3, :3].T @ ex['turn'][nm] @ s.rest[i, :3, :3])
            if s.world[i]:                                                # small world turns, growing along the chain
                yw, pt, rl = ex.get(ch, lambda x: (0, 0, 0))(x); ax = R[i] @ s.rest[i, :3, :3].T @ X; ax[1] = 0; R[i] = rot(Y, yw) @ rot(unit(ax), pt) @ R[i]
            elif nm.startswith(('wing_upperarm', 'wing_hand')):          # closed wings ride on the chest; they breathe and settle at the shoulder, the hand a little later
                rl = ex.get('wing', lambda x: (0, 0, 0))(x)[2]*(1. if nm[5] == 'u' else .35); B = s.rest[s.par[i], :3, :3]; L[i, :3, :3] = B.T @ rot(Z, rl*(-1 if nm[-1] == 'R' else 1)) @ B @ L[i, :3, :3]
        p = s.ix['pelvis']; root = np.linalg.inv(s.key[0][s.par[p]][:3, :3]) if s.par[p] >= 0 else np.eye(3); L[p, :3, 3] += root @ (np.array(ex.get('move', (0, 0, 0)))*s.U+[0, up, 0]); W = s.fk(L, R, s.world)
        for k, nm in enumerate(s.tl):                                     # the tail lies on the floor, it does not go through
            i = s.ix[nm]; W[i, :3, 3] = (W[s.par[i]] @ L[i])[:3, 3]
            if k+1 < len(s.tl):
                j = s.ix[s.tl[k+1]]; d = W[i, :3, :3] @ L[j, :3, 3]; ln = np.linalg.norm(d); y = s.tmin[j]-W[i, 1, 3]
                if d[1] < y: y = min(y, .8*ln); h = unit(np.array([d[0], 0, d[2]])); W[i, :3, :3] = between(d, h*np.sqrt(ln*ln-y*y)+Y*y) @ W[i, :3, :3]
        goal = {}
        for *_, e, sg in LEGS:
            v, lift, tip = paw[e]; a = min(int(v), 2); f = v-a; A, B = (s.key[q][s.ix[e]] for q in (a, a+1)); d = 'ball_'+e[-1] if e[0] == 'f' else e; A, B = (s.key[q][s.ix[d]] for q in (a, a+1)); goal[e] = (A[:3, 3]*(1-f)+B[:3, 3]*f+Y*lift*s.U, rot(X, tip) @ slerp(A[:3, :3], B[:3, :3], f))
            if d != e: v = float(np.clip(u('hip', 0.), 0, 3)); a = min(int(v), 2); goal[e] += (rot(X, tip) @ slerp(s.key[a][s.ix[e], :3, :3], s.key[a+1][s.ix[e], :3, :3], v-a),)
        ex['off'] = s.paws(W, L, goal, {a: float(np.clip(u('chest' if a[0] == 'u' else 'hip', 0.), 0, 3)) for a, *_ in LEGS})/s.U; return W

    def close(s, k):
        """closed wings of the sitting (k=1) or lying (k=2) body: the idle fold, changed as little as needed to clear body, tail and floor"""
        S = Solver(s.G, [s.key[k]], s.g0+.004*s.size); starts = [s.fx['fold' if k == 1 else 'fold_sleep'], s.fx['fold_sleep' if k == 1 else 'fold'], None]; best = None
        for n, x0 in enumerate(starts):                                   # stuck in the body or held far out: look from other starting folds
            c = S.search(x0, 160, True) if x0 is not None else S.search(n=260); c = (S.cost(c[1]), c[1]); best = c if best is None or c[0] < best[0] else best; q = S.terms(best[1])
            if q[0] < 12 and q[3] < .19: break
        x = best[1]; s.key[k] = S.F.put(s.key[k], S.F.local(x)); s.loc[k] = s.local(s.key[k]); return f'{"sit" if k == 1 else "lie"} fold {np.round(x, 2).tolist()} body, self, up, out, floor, dip {S.terms(x).round(2).tolist()}'

    def clip_of(s, fn, N):
        sp = [fn(float(t), N) for t in range(N+1)]; dip = np.zeros(N+1); edge = ease(np.minimum(np.arange(N+1), N-np.arange(N+1))/5); f = lambda y: [s.frame(u, q, e, h) for (u, q, e), h in zip(sp, y)]
        for _ in range(6):                                                # a paw out of reach: the hips dip until it is planted again
            f(-dip); miss = np.array([e['off'] for *_, e in sp])*s.U
            if miss.max() < .002*s.U: break
            dip = (dip+gaussian_filter1d(maximum_filter1d(1.25*miss, 7), 2.5))*edge
        W = f(-dip); need = np.maximum(s.floor-np.array([s.low(w, s.torso) for w in W]), 0)
        if need.max() > 1e-4: need[[0, -1]] = 0; need = gaussian_filter1d(maximum_filter1d(need, 5), 1.5); W = f(need*edge-dip)
        return np.stack(W), dict(dip=dip.max()/s.U, lift=need.max()/s.U, reach=max(e['off'] for *_, e in sp))


def step(t, a, b, v0, v1, h=.10, tip=16):
    """(place on the row, lift, toe tip angle) of a paw that steps between frames a and b"""
    x = np.clip((t-a)/(b-a), 0, 1); return v0+(v1-v0)*ease(x), h*S(np.pi*x)**1.3 if 0 < x < 1 else 0., tip*S(np.pi*x)*(1-x)*1.6 if 0 < x < 1 else 0.


def steps(t, *k): return step(t, *next((q for q in k if t < q[1]), k[-1]), .08)


def settle(t, a, per=11, damp=5.):
    """damped swing after a contact at frame a"""
    x = t-a; return S(TAU*x/per)*np.exp(-x/damp) if x > 0 else 0.


def row(t, keys, lag): return lambda ch, x: kf(t-lag[ch][0]-lag[ch][1]*x, *keys.get(ch, keys['hip']))


def sit_down(t, N):                                                       # 74 frames: look back, hind paws step under, hips drop, body sinks into the pose
    hip = [(0, 0), (8, 0), (18, .12), (27, .36), (39, .90), (45, 1.), (N, 1)]; end = lambda k: max(0., 1-((t-(N-10))/10 if t > N-10 else 0))
    lag = dict(hip=(0, 0), chest=(1, 0), neck=(2, 6), tail=(1, 11), wing=(2, 6)); c = 45; w = settle(t, c)*end(0)
    ex = dict(move=(.045*(bump(t, 5, 20)-bump(t, 17, 33)), -.035*bump(t, 1, 13)-.018*bump(t, 41, 51), .03*bump(t, 2, 16)), breath=.9*bump(t, 0, 20)-.8*bump(t, 45, 67), lids=max(.9*bump(t, 38, 46), .25*bump(t, 46, 68)),
              neck=lambda x: (10*x*bump(t, 6, 34), 7*x*bump(t, 2, 22)+5*w*x, 0), tail=lambda x: (7*x*settle(t-6*x, c-4, 18, 9)*end(0), 0, 0), wing=lambda x: (0, 0, 7*bump(t, 12, 40)*(1-.3*x)+2.5*settle(t-4*x, c)*end(0)))
    paw = dict(hand_L=(0, 0, 0), hand_R=(0, 0, 0), foot_L=step(t, 7, 17, 0, 1, .06, 8), foot_R=step(t, 17, 27, 0, 1, .05, 8)); return row(t, dict(hip=hip), lag), paw, ex


def lie_down(t, N):                                                       # 84 frames: one front paw after the other goes forward, elbows bend, chest comes down, hips roll in
    ch = [(0, 1), (8, 1), (26, 1.30), (36, 1.48), (46, 1.76), (59, 2), (N, 2)]; hp = ch; end = max(0., 1-((t-(N-10))/10 if t > N-10 else 0)); w = settle(t, 58)*end
    ex = dict(move=(.035*(bump(t, 6, 24)-bump(t, 22, 42)), -.012*bump(t, 54, 66), 0), breath=.8*bump(t, 0, 24)-1.1*bump(t, 58, 80), lids=max(.9*bump(t, 50, 59), .3*bump(t, 59, 80)),
              neck=lambda x: (-9*x*bump(t, 6, 30)+7*x*bump(t, 26, 52), 12*x*bump(t, 4, 46)+5*x*w, 0), tail=lambda x: (6*x*settle(t-6*x, 52, 20, 9)*end, 0, 0), wing=lambda x: (0, 0, 8*bump(t, 14, 62)*(1-.3*x)+2.5*settle(t-4*x, 58)*end))
    lag = dict(hip=(0, 0), chest=(0, 0), neck=(2, 5), tail=(2, 9), wing=(2, 6)); return row(t, dict(hip=hp, chest=ch, neck=ch, wing=ch, tail=hp), lag), dict(hand_L=steps(t, (8, 18, 1, 1.45), (32, 42, 1.45, 2)), hand_R=steps(t, (20, 30, 1, 1.45), (44, 54, 1.45, 2)), foot_L=step(t, 40, 51, 1, 2, .025, 4), foot_R=step(t, 50, 61, 1, 2, .025, 4)), ex


def wake(t, N):                                                           # 90 frames: eyes and head first, chest pushes up, paws walk back, hips rise, small shake-out
    hd = [(0, 3), (3, 3), (16, 2), (24, 1.95), (46, 1), (52, .95), (68, 0), (N, 0)]; ch = [(0, 3), (13, 2), (16, 2), (26, 1.72), (34, 1.45), (48, 1), (53, .94), (69, 0), (N, 0)]; hp = ch; end = max(0., 1-((t-(N-8))/8 if t > N-8 else 0)); w = settle(t, 68)*end
    ex = dict(move=(.04*(bump(t, 24, 38)-bump(t, 34, 48)+.8*bump(t, 49, 60)-.8*bump(t, 57, 68)), -.02*bump(t, 45, 55)-.02*bump(t, 66, 76), .03*bump(t, 46, 62)), breath=1.2*bump(t, 2, 26)-.6*bump(t, 60, 80), lids=max(kf(t, (0, 1), (3, 1), (10, .25), (13, .7), (18, 0), (N, 0)), .9*bump(t, 50, 57)),
              neck=lambda x: (0, -6*x*bump(t, 12, 34)+9*x*bump(t, 44, 64)+4*x*w, 5*x*w), tail=lambda x: (7*x*settle(t-6*x, 58, 18, 8)*end, 0, 0), wing=lambda x: (0, 0, 8*bump(t, 20, 60)*(1-.3*x)+3*settle(t-4*x, 66)*end))
    lag = dict(hip=(0, 0), chest=(0, 0), neck=(0, 3), tail=(1, 8), wing=(1, 5)); return row(t, dict(hip=hp, chest=ch, neck=hd, wing=ch, tail=hp), lag), dict(hand_L=steps(t, (19, 26, 2, 1.45), (34, 41, 1.45, 1)), hand_R=steps(t, (27, 34, 2, 1.45), (42, 49, 1.45, 1)), foot_L=step(t, 57, 67, 1, 0, .06, 8) if t > 40 else step(t, 18, 27, 2, 1, .025, 4), foot_R=step(t, 67, 77, 1, 0, .06, 8) if t > 40 else step(t, 27, 36, 2, 1, .025, 4)), ex


def loop(place, amp):
    def fn(t, N):                                                          # 180 frames: two breaths, one slow look to each side, two blinks, tail tip alive
        f = TAU*t/N; br = S(2*f+.35*S(2*f)); late = S(2*f-.7)-S(-.7); look = kf(t, (0, 0), (28, 0), (46, 1), (78, .92), (98, 0), (112, 0), (130, -.75), (154, -.7), (N, 0)); tilt = bump(t, 50, 80); fl = settle(t, 60)-settle(t, 141); tail = lambda x: (amp['tail']*x*x*(S(f-2.2*x)-S(-2.2*x)+.35*(S(3*f-3*x)-S(-3*x)))*1., 0, 0)
        ex = dict(move=(.010*S(f), .003*br, 0), breath=br, lids=max(bump(t, 40, 48), bump(t, 124, 133), amp['lid']*S(np.pi*t/N)**2), neck=lambda x: (amp['look']*look*x, amp['nod']*late*x+3*x*bump(t, 98, 120), 0), tail=tail, wing=lambda x: (0, 0, .7*(S(2*f-.5-.8*x)-S(-.5-.8*x))),
                  turn={n: rot(X, 7*fl) for n in EARS})
        return (lambda ch, x: float(place)), {l[2]: (float(place), 0, 0) for l in LEGS}, ex
    return fn


EARS = []
CLIPS = dict(sit_down=(74, sit_down), sit=(180, loop(1, dict(look=26, nod=1.4, tail=9, lid=.10))), lie_down=(84, lie_down), lie=(180, loop(2, dict(look=20, nod=1.2, tail=7, lid=.30))), wake=(90, wake))
MARK = dict(wake_from_lie=16/FPS, wake_from_sit=48/FPS)                    # wake passes the lying and the sitting pose here


def add(sp, src, dst, **o):
    G = GlbRig(src); assert 'fold' in G.g['asset'].get('extras', {}), 'run fold_solve.py first'; s = Rest(G, {**PAR, **o}); EARS[:] = [n for n in s.n if n.startswith('ear')]; g, b = read(src); b = bytearray(b); par = np.array(s.par); ks = par >= 0; base = G.world(); r = G.parent.get(G.joints[0]); assert not {a['name'] for a in g['animations']} & set(CLIPS); lod = wing_hits.parts(G); rep = [f'sit pitch {s.sit[0]:.0f} drop {s.sit[1]:.2f} back {s.sit[2]:.2f}']; hist = {}
    for k, c in ((1, 'sit'), (2, 'lie')): rep.append(s.close(k))
    for name, (N, fn) in CLIPS.items():
        best = None
        for out in (0, 5, 10, 15):                                        # wings touch the body or the tail on the way: carry them further out
            def wide(t, N):
                u, q, e = fn(t, N); w0 = e['wing']; return u, q, {**e, 'wing': lambda x: tuple(np.add(w0(x), (0, 0, out*S(np.pi*t/N)**.8)))}
            W, info = s.clip_of(wide, N); hit = [wing_hits.touch(lod, w @ G.ibm, True) for w in W[::3]]; score = sum(map(sum, hit))
            if best is None or score < .9*best[0]: best = score, W, info, hit, out
            if not score or name in ('sit', 'lie'): break
        _, W, info, hit, out = best; hist[name] = W; rep.append(f"{name}: hip dip {info['dip']:.2f} wings out {out} lift {info['lift']:.3f} reach miss {info['reach']:.4f} wing-body {max(h[0] for h in hit)}@{3*int(np.argmax([h[0] for h in hit]))} wing-wing {max(h[1] for h in hit)}")
        L = np.stack([s.local(w) for w in W]); n = N+1; ti = add_acc(g, b, (np.arange(n)/FPS).astype(np.float32)[:, None], 5126, 'SCALAR', True, None); an = dict(name=name, channels=[], samplers=[])
        for i, j in enumerate(G.joints):
            sc = np.linalg.norm(L[:, i, :3, :3], axis=1).astype(np.float32); q = Q.from_matrix(L[:, i, :3, :3]/sc[:, None, :]).as_quat().astype(np.float32); t = L[:, i, :3, 3].astype(np.float32)
            for k in range(1, n): q[k] *= -1 if q[k] @ q[k-1] < 0 else 1
            for pa, v, ty, need in (('rotation', q, 'VEC4', True), ('translation', t, 'VEC3', np.abs(t-np.array(g['nodes'][j].get('translation', [0, 0, 0]))).max() > 1e-5), ('scale', sc, 'VEC3', np.abs(sc-1).max() > 1e-4)):
                if need: an['channels'].append(dict(sampler=len(an['samplers']), target=dict(node=j, path=pa))); an['samplers'].append(dict(input=ti, output=add_acc(g, b, v, 5126, ty, target=None), interpolation='LINEAR'))
        g['animations'].append(an)
    d = lambda a, c: np.abs(a[:, :3, 3]-c[:, :3, 3]).max()/s.size; H = hist
    ends = dict(idle_sitdown=d(s.key[0], H['sit_down'][0]), sitdown_sit=d(H['sit_down'][-1], H['sit'][0]), sit_loop=d(H['sit'][0], H['sit'][-1]), sit_liedown=d(H['sit'][-1], H['lie_down'][0]), liedown_lie=d(H['lie_down'][-1], H['lie'][0]), lie_loop=d(H['lie'][0], H['lie'][-1]), sleep_wake=d(s.key[3], H['wake'][0]), wake_idle=d(H['wake'][-1], s.key[0]))
    pathlib.Path(dst).parent.mkdir(parents=True, exist_ok=True); write(dst, g, compact(g, bytes(b), {})); print(sp, '|', '\n   '.join(rep), '\n   joins (share of size):', {k: round(float(v), 5) for k, v in ends.items()}, flush=True); assert max(ends.values()) < 2e-3, 'clips do not join'


if __name__ == '__main__': add(*sys.argv[1:4], **{k: float(v) for k, v in (x.split('=') for x in sys.argv[4:])})
