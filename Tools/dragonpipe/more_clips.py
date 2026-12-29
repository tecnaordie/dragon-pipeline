"""Second clip set for finished game GLBs. Adults: dive, hover, bank_l, bank_r. Hatchlings: pounce, scared, whine, sniff, sit.
The clips are added, the 12 old ones stay as they are. Every bone chain reacts late (own lag per joint), a wing beat is 38 % down and 62 % up.
Made for the way the game plays them (DragonAnimInstance): the pawn itself pitches in a dive and rolls in a turn, so dive and bank hold NO whole-body pitch
or roll; frame 0 of a bank clip is the full bank pose, made on frame 0 of glide (BankBasePose). scared is a one-shot, all other clips are exact loops.
usage: py more_clips.py <in.glb> <out.glb> [clip,clip]        self test: py more_clips.py --test"""
import functools
import os, sys, json, pathlib
os.environ.setdefault('DRAGONPIPE_SPECIES', 'dragon_j_adult')
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation as Q
from rigposes import Poser, rot, unit, between, skin, X, Y, Z
from glbskin import GlbRig
from mh_common import read, write, add_acc
import wing_hits
from cute_clips import mix, bump, plat, ease, gait
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]/'dragonpipe_adult'))
from adult_eyes import compact
TAU = 2*np.pi; S, C = np.sin, np.cos; FPS = 30.
DOWN = .38                                                             # share of a wing beat that goes down


def beat(u):
    """1 at the top, -1 at the bottom of the stroke, fast down and slow up"""
    u = u % 1; a = (.5-DOWN)/((1-C(TAU*DOWN))/2); return C(TAU*(u+a*(1-C(TAU*u))/2))


def kf(t, *k):
    """keys (frame, value), smooth, no overshoot that is not written down"""
    return float(_curve(tuple(map(tuple, k)))(np.clip(t, k[0][0], k[-1][0])))


@functools.lru_cache(4096)
def _curve(k): a = np.array(k, float); return PchipInterpolator(a[:, 0], a[:, 1])


def part(R, k): return Q.from_rotvec(Q.from_matrix(R).as_rotvec()*k).as_matrix()


class Act(Poser):
    def __init__(s, G, adult):
        super().__init__(G); s.adult = adult; s.up = s.top = s.bow = s.hike = 0.; s.g0 = s.H[s.ix['root'], 1]; s.U = s.H[s.ix['pelvis'], 1]-s.g0; f = lambda p: sorted(n for n in s.n if n.startswith(p) and n[-1].isdigit()); s.sp, s.nk, s.tl = f('spine_'), f('neck_'), f('tail_')
        s.open = s.rel(s.clip('glide', 0)); s.fold = s.rel(s.poses()['folded'] if adult else s.clip('idle', 0)); s.fingers = max(int(n.split('_')[2]) for n in s.n if n.startswith('wing_finger_')); s.fly = s.clip('glide', 0)[s.ix['pelvis'], :3, 3]-s.H[s.ix['pelvis']]
        W = s.clip('glide', 0); at = lambda n: W[s.ix[n], :3, 3]; el = lambda a, b: np.degrees(np.arctan2((b-a)[1], (b-a)[0])); a, h, e = at('wing_upperarm_L'), at('wing_hand_L'), at(f'wing_finger_{(s.fingers+1)//2}_03_L'); s.high = ((el(a, e)-21)+(el(h, e)+16))/2      # wings of the glide pose steeper than on dragon_j_adult, degrees
        node = lambda t: [np.array(m) for m in s.local('blink', t)]; s.lid0, s.lid1 = node(0), node(.18); s.eyes = [i for i, n in enumerate(s.n) if n.startswith('eye')]; s.size = float(np.ptp(next(m for k, m in G.meshes.items() if k.endswith('Proxy'))['P'], axis=0).max())
        m = next(v for k, v in G.meshes.items() if k.endswith('LOD2')); d = m['J'][np.arange(len(m['P'])), m['W'].argmax(1)]; s.m = m; s.dom = d; s.rad = {}
        for a, n in enumerate(s.tl):                                   # half thickness of the tail below its own bones
            v = m['P'][d == s.ix[n]]; b = s.H[s.ix[s.tl[a+1]]] if a+1 < len(s.tl) else s.H[s.ix[n]]*2-s.H[s.ix[s.tl[a-1]]]; y = (s.H[s.ix[n], 1]+b[1])/2; s.rad[n] = float(max(.004*s.size, y-np.percentile(v[:, 1], 3))) if len(v) > 5 else .01*s.size

    def local(s, clip, t):
        W = s.G.world(clip, t); return [np.linalg.inv(W[s.G.joints[s.par[i]]]) @ W[j] if s.par[i] >= 0 else W[j] for i, j in enumerate(s.G.joints)]

    def rel(s, W):
        A = W[:, :3, :3] @ s.rest[:, :3, :3].transpose(0, 2, 1); P = W[:, :3, 3]; return [(A[p].T @ A[i], A[p].T @ (P[i]-P[p])) if p >= 0 else (A[i], P[i]) for i, p in enumerate(s.par)]

    def build(s, turn=None, move=(0, 0, 0), feet=None, breath=0., wing=None, head=None, lay=0., sweep=None, lift=None, air=None, **_):
        """turn {bone: R in the parent's axes}, feet {bone: (offset in pelvis heights, pitch, yaw)} = two-bone IK, wing(side, joint) -> dict,
        head = (R in world axes, share), lay = how much the tail lies on the floor, lift(x) = height above it in pelvis heights, sweep(x) = its heading in degrees, air = body from glide (adults)"""
        H = s.H; n = len(s.n); A = np.zeros((n, 3, 3)); P = np.zeros((n, 3)); D = {}; fix = {}; turn = turn or {}; air = s.adult if air is None else air; psi = None
        for i, nm in enumerate(s.n):
            p = s.par[i]; par = A[p] if p >= 0 else np.eye(3); R, o = s.open[i] if air else (np.eye(3), H[i]-H[p] if p >= 0 else H[i]); sd = nm[-1]; sg = 1 if sd == 'L' else -1
            if nm.startswith('wing_') and sd in 'LR':
                q = nm.split('_'); lv = 'scap' if q[1] == 'scapula' else q[1]; g = int(q[2]) if len(q) == 5 else 0; w = wing(sd, lv, g); k = w['k']; (Ra, oa), (Rb, ob) = s.open[i], s.fold[i]; root = not s.n[p].startswith('wing_'); c = np.eye(3) if root else D[p][1]; chest = par if root else D[p][0]
                c = c @ Ra @ part(Ra.T @ Rb, k); o = oa+(ob-oa)*k; f = dict(scap=.18, root=.36).get(lv, 1.); w['th'] = w.get('th', 0)+s.up; dyn = rot(Z, sg*w.get('th', 0)*f) @ rot(Y, sg*w.get('sw', 0)*f) @ rot(X, w.get('tw', 0)*(f == 1))
                if lv in ('root', 'upperarm'): o = o+np.array([sg*.30*s.U*max(0, w.get('th', 0)/50)**2*(.24 if lv == 'root' else .76), 0, 0])
                q0 = P[p]+par @ o; A[i] = chest @ dyn @ c; P[i] = q0; D[i] = (chest, c); continue
            q = P[p]+par @ o if p >= 0 else o.copy(); d = turn[nm] @ R if nm in turn else R; a = par @ d
            if nm == 'pelvis': q = q+np.array(move)*s.U
            if nm == 'chest_breath': q = q+a @ np.array([0, -.012, .012])*s.U*breath
            if nm == 'belly_breath': q = q+a @ np.array([0, -.008, 0])*s.U*breath
            if nm == 'head' and head: a = a @ part(a.T @ head[0], head[1])
            if lay and nm in s.tl:
                j = s.tl.index(nm); nx = H[s.ix[s.tl[j+1]]]-H[i] if j+1 < len(s.tl) else H[i]-H[s.par[i]]; L = np.linalg.norm(nx); e = a @ nx; want = s.g0+s.rad[nm]*.95-q[1]+(lift(j/len(s.tl))*s.U if lift else 0); y = np.clip(want, -.78*L, .8*L); psi = sweep(j/len(s.tl)); body = A[s.ix['pelvis']]; fw = body @ np.array([0, 0, -1.]); fw[1] = 0; h = rot(Y, psi) @ unit(fw)
                t = h*np.sqrt(max(L*L-y*y, 0))+np.array([0, y, 0]); z0 = unit(nx); up0 = unit(Y-z0*(Y @ z0)); z1 = unit(t); up1 = unit(Y-z1*(Y @ z1)); F = lambda z, v: np.stack([np.cross(v, z), v, z], 1); a = a @ part(a.T @ F(z1, up1) @ F(z0, up0).T, lay)
            if not s.adult and nm in s.tl:                             # no tail joint goes through the floor
                j = s.tl.index(nm); nx = H[s.ix[s.tl[j+1]]]-H[i] if j+1 < len(s.tl) else H[i]-H[s.par[i]]; L = np.linalg.norm(nx); e = a @ nx; y = np.clip(s.g0+s.rad[nm]*.95-q[1], -L, .8*L)
                if e[1] < y: hz = unit(np.array([e[0], 0, e[2]])); a = between(e, hz*np.sqrt(L*L-y*y)+np.array([0, y, 0])) @ a
            if feet and nm[:-2] in ('upperarm', 'thigh'):
                m, f = (s.ix[k+sd] for k in (('forearm_', 'hand_') if nm[0] == 'u' else ('shin_', 'foot_'))); off, pitch, yaw = feet.get(s.n[f], ((0, 0, 0), 0, 0)); T = H[f]+np.array([sg*off[0], off[1], off[2]])*s.U; l1, l2 = np.linalg.norm(H[m]-H[i]), np.linalg.norm(H[f]-H[m])
                v = T-q; dd = np.linalg.norm(v); u = v/dd; r = np.clip(dd, abs(l1-l2)*1.02, (l1+l2)*.998); c = (l1*l1-l2*l2+r*r)/(2*r); ax = unit(H[f]-H[i]); k = H[m]-H[i]; kr = k-ax*(k @ ax); k = par @ kr; k = k-u*(k @ u); M = q+u*c+unit(k)*np.sqrt(max(0, l1*l1-c*c)); E = q+u*r
                fr = lambda a1, n1: np.stack([a1, np.cross(n1, a1), n1], 1); b0 = lambda a0, a1: fr(a1, unit(np.cross(u, k))) @ fr(a0, unit(np.cross(ax, kr))).T; a = b0(unit(H[m]-H[i]), unit(M-q)); fix[m] = (M, b0(unit(H[f]-H[m]), unit(E-M))); fix[f] = (E, rot(Y, sg*yaw) @ rot(X, pitch))      # frames from the normal of the bend plane: the knee direction flips by 180 deg in a deep fold
            if i in fix: q, a = fix[i]
            A[i], P[i] = a, q
        W = np.tile(np.eye(4), (n, 1, 1)); W[:, :3, :3] = A @ s.rest[:, :3, :3]; W[:, :3, 3] = P; return W

    def chain(s, names, ax, deg, w=None):
        w = np.ones(len(names)) if w is None else np.asarray(w, float); return {n: rot(ax, float(d)) for n, d in zip(names, np.broadcast_to(deg, len(names))*w/w.sum())}

    def tail(s, yaw, pitch=lambda x: 0.):
        N = len(s.tl); return {n: rot(Y, float(yaw(i/N))*12/N) @ rot(X, float(pitch(i/N))*12/N) for i, n in enumerate(s.tl)}

    def frills(s, fold, lift=0., one=0.):
        return {n: rot(Z, (1 if n[-1] == 'L' else -1)*(lift+(one if n[-1] == 'L' else 0))) @ rot(X, fold) for n in s.n if n.startswith('ear')}


LAG = dict(scap=0, root=0, upperarm=0, forearm=1.1, hand=2.3)          # frames; bigger lags (notes: 3/6/8-14) bend the wing by 60 deg and more
def lag(lv, g, k): return LAG.get(lv, 3.2+1.6*(g-1)/max(k-1, 1))


# ------------------------------------------------------------------ adults
def hover(s, t, N):
    u = t/N; f = TAU*u; lift = -C(TAU*(u-.27)); k = s.fingers           # lowest while the wings press, then the body is thrown up
    def wing(sd, lv, g):
        v = u-lag(lv, g, k)/N; b = beat(v); up = bump((v-.36) % 1, 0., .60); hit = bump((v+.02) % 1, 0., .40)
        return dict(th=8-.7*s.high+52*b-s.top*((1+b)/2)**2, sw=-13*hit+9*up, tw=13*hit-15*up, k=dict(scap=0, root=0, upperarm=.10*up, forearm=.40*up, hand=.42*up).get(lv, .40*up))
    d = f-.55                                                          # legs hang and swing late
    leg = {n: rot(X, a+b*S(d-p)) for n, a, b, p in (('upperarm_L', 8, 5, 0), ('upperarm_R', 14, 5, .5), ('forearm_L', -16, 6, .7), ('forearm_R', -22, 6, 1.2), ('hand_L', 12, 8, 1.3), ('hand_R', 16, 8, 1.8), ('thigh_L', -13, 5, .2), ('thigh_R', -20, 5, .7), ('shin_L', 14, 7, .9), ('shin_R', 20, 7, 1.4), ('foot_L', -10, 9, 1.6), ('foot_R', -14, 9, 2.1))}
    turn = mix(s.chain(['pelvis'], X, -31+3.2*S(f-1.1)), s.chain(['pelvis'], Z, 1.6*S(f/1+2)), s.chain(s.sp, X, -5-3.5*C(f-2.1)), leg,
               s.tail(lambda x: (.35+1.0*x)*S(f-2.4*x), lambda x: -2.4*(1-x)+(1.3+1.6*x)*C(f-1.2-2.4*x)), s.frills(7*C(f-2.6), 3*C(f-2.6)), {'jaw': rot(X, 2.5+2*S(f-.4))})
    return dict(turn=turn, move=(.012*S(f), .075*lift, .03*S(f-.9)), wing=wing, breath=1.1*C(f-.8), still=.82, nose=3.)


def dive(s, t, N):
    u = t/N; f = TAU*u; k = s.fingers; buzz = lambda x, p=0.: x*S(TAU*17*u+p)*(.65+.35*S(2*f+p))
    def wing(sd, lv, g):
        p = 0. if sd == 'L' else 1.9; v = f-lag(lv, g, k)*.25; tip = g > 0
        return dict(th=-26-.6*s.high+1.4*S(v+p*.3)+(buzz(.75, g+p) if tip else 0), sw=24+1.2*S(2*v+p), tw=4+1.5*S(v), k=dict(scap=.5, root=.5, upperarm=.60, forearm=.76, hand=.66).get(lv, .80)+.015*S(2*v+p))
    leg = {n: rot(X, a+b*S(f-p)) for n, a, b, p in (('upperarm_L', 5, 1.2, 0), ('upperarm_R', 6, 1.2, .9), ('hand_L', 6, 2, .5), ('hand_R', 5, 2, 1.4), ('thigh_L', 5, 1.2, .5), ('thigh_R', 6, 1.2, 1.5), ('foot_L', 8, 2, 1.), ('foot_R', 7, 2, 2.))}
    turn = mix(s.chain(['pelvis'], Z, 1.5*S(f)), s.chain(s.sp, X, 3+.8*S(2*f)), leg, s.chain(s.nk, X, 22+1.2*S(2*f-.6)), s.chain(s.nk, Y, 1.5*S(f-.5)), {'head': rot(X, -9) @ rot(Z, -1.5*S(f-.4))},
               s.tail(lambda x: (.2+.7*x)*S(f-2.2*x)+buzz(.55*max(0, x-.6)), lambda x: -1.0*(1-x)+.5*S(2*f-2*x)), s.frills(-15+buzz(1.3), -7))
    return dict(turn=turn, move=(.012*S(f), .010*S(2*f), 0), wing=wing, breath=.5*S(2*f))


def bank(sign):
    """sign +1 = turn to the dragon's left (+X)"""
    def fn(s, t, N):
        u = t/N; f = TAU*u; k = s.fingers
        def wing(sd, lv, g):
            inner = (sd == 'L') == (sign > 0); v = f-lag(lv, g, k)*TAU/N*1.6; fl = S(v)+.35*S(3*v+1)
            if inner: return dict(th=-11-.25*max(s.high, 0)+2.0*fl, sw=7+1.5*S(v-.6), tw=-3+1.5*fl, k=dict(scap=.05, root=.05, upperarm=.12, forearm=.26, hand=.18).get(lv, .20)+.02*S(v))
            return dict(th=11-.4*max(s.high, 0)-s.top+2.6*fl+(3 if g else 0), sw=-13+1.2*S(v), tw=-8+2*fl, k=0.)
        a = 1+.05*S(f-.4)
        leg = {n: rot(Z, -sign*z) @ rot(X, x+1.5*S(f-p)) for n, z, x, p in (('upperarm_L', 5, 3, 0), ('upperarm_R', 5, 0, 1), ('thigh_L', 7, 2, .6), ('thigh_R', 7, -3, 1.6), ('foot_L', 0, 5, 1.2), ('foot_R', 0, 3, 2.2))}
        turn = mix(s.chain(['pelvis'], Z, -sign*3*a), s.chain(s.sp, Z, -sign*7*a), s.chain(s.sp, Y, sign*9*a), s.chain(s.sp, X, -4+1.*S(f)), leg,
                   s.chain(s.nk, Y, sign*24*(1+.04*S(f)), np.linspace(.7, 1.3, len(s.nk))), s.chain(s.nk, Z, sign*8*a), s.chain(s.nk, X, -3+1.2*S(f-.7)), {'head': rot(Y, sign*(11+1.2*S(f+.5))) @ rot(Z, sign*8)},
                   s.tail(lambda x: -sign*(1.6+1.9*x)+(.2+.6*x)*S(f-2.6*x), lambda x: .3*(1-x)+.35*S(f-1-2*x)), {s.tl[j]: rot(Z, sign*2.2) for j in range(4)}, s.frills(3*S(f-1.2), 0, 0))
        return dict(turn=turn, move=(sign*.01*S(f), .018*S(f-.3), 0), wing=wing, breath=S(f))
    return fn


# ------------------------------------------------------------------ hatchlings
FEET = ('hand_L', 'hand_R', 'foot_L', 'foot_R')
def folded(th=0., sw=0., k=1., tw=0., **side):
    def wing(sd, lv, g):
        o = side.get(sd, {}); kk = o.get('k', k); late = 1-.0*g; return dict(th=o.get('th', th)*late, sw=o.get('sw', sw), tw=o.get('tw', tw), k=kk)
    return wing


def pounce(s, t, N):
    f = lambda *k: kf(t, *k); w = TAU*4*t/FPS                          # 4 Hz hip wiggle
    wig = f((0, 0), (4, 1), (13, 1.15), (17, 0), (N, 0)); low = f((0, 0), (6, 1), (15, 1.05), (21, 1.75), (24, .25), (27, 0), (33, .1), (38, 1.25), (42, .55), (46, .8), (N, 0)); air = f((21, 0), (23, .12), (28, 1), (30.5, .93), (35, 0)); hair = f((22, 0), (24.5, .10), (30, 1), (33, .85), (38, 0))
    z = f((0, 0), (7, -.05), (17, -.10), (21.5, -.24), (25, .02), (31, .24), (35, .27), (39, .36), (43, .22), (47, .10), (N, 0)); y = .60*air-.17*low+.035*bump(t, 43.5, 48)
    pit = f((0, 0), (6, 8), (15, 9), (21, 13), (24, -17), (28, -9), (32, 9), (35, 15), (39, 9), (43, -3), (47, 2), (N, 0)); flare = f((19, 0), (22, .1), (25, .95), (31, .8), (35, .55), (38, .9), (40, .35), (42, .75), (45, .15), (49, 0)); flap = f((22, 0), (24, 20), (28, -4), (33, 16), (36, 34), (38.5, -20), (41, 26), (44, 0), (N, 0))
    slap = f((36, 0), (39, 1), (41.2, -1), (43, .45), (46, -.25), (N, 0)); land = f((30, 0), (34, .30), (38, .30), (42, .30), (45, 0)); stepL, stepR = (f((a, 0), (a+5, 1)) for a in (40, 44)); up = lambda a: .10*max(0., S(np.pi*np.clip((t-a)/5, 0, 1)))
    reach = f((22, 0), (27, 1), (35, 1), (N, 1)) if t > 22 else 0.
    q = s.top/27; gap = s.top*flare*.5; flap = flap*(1-q) if flap > 0 else flap;                     # horns and frills away from the raised wings
    front = lambda q, a: ((.02, .60*air+.05*air+up(a), .30*reach*(1-q)-.0*land), f((22, 0), (25, 34), (31, -12), (35, 0)), 0); hz = f((22, 0), (25, -.20), (30, -.22), (35, .08), (38, .06), (N, .06)); back = lambda q, a: ((.03, .60*hair+up(a), hz*(1-q)), f((21, 0), (23.5, 38), (27, 62), (33, 20), (38, 0)), 0)
    ft = dict(hand_L=front(stepL, 40), hand_R=front(stepR, 44), foot_L=back(f((42, 0), (47, 1)), 42), foot_R=back(f((46, 0), (51, 1)), 46)); head = f((0, 0), (6, -10), (15, -12), (21, -8), (24, 4), (29, 8), (35, -12), (39, 12), (43, -5), (47, 2), (N, 0))
    turn = mix(s.chain(['pelvis'], X, pit), s.chain(['pelvis'], Y, 8*wig*S(w)), s.chain(['pelvis'], Z, -4.5*wig*S(w-.25)), s.chain(s.sp, X, .45*pit+f((20, 0), (24, -12), (30, 6), (38, 10), (44, 0))), s.chain(s.sp, Y, -8*wig*S(w-.3)), s.chain(s.nk, X, (-1.25*pit+.6*head)*(1-.6*s.top/27)), s.chain(s.nk, Y, f((0, 0), (8, 3), (14, -3), (20, 0), (39, 0), (43, -6), (47, 5), (N, 0))),
               {'head': rot(X, head) @ rot(Z, f((0, 0), (6, 7), (12, -7), (19, 0), (38, 0), (42, 9), (47, -5), (N, 0))), 'jaw': rot(X, f((0, 0), (15, 3), (21, 0), (25, 17), (32, 12), (36, 2), (39, 9), (45, 5), (N, 0)))},
               s.tail(lambda x: (1.0+3.4*x)*wig*S(w-1.26-2.4*x)+(1.2+1.6*x)*f((38, 0), (41, 1), (44, -1), (47, .5), (N, 0)), lambda x: 1.7*wig*(1-x)+f((20, 0), (24, 1), (32, .6), (36, 0))*(1.0-1.9*x)+2.6*slap*(1-.45*x)+s.hike*f((19, 0), (23, 1), (28, 1), (34, 0), (38, 0), (41, 1), (43, 1), (48, 0))), s.frills((1-s.top/27)*f((0, 0), (6, 9), (18, 14), (23, -10), (30, -20), (37, 14), (41, -8), (46, 5), (N, 0)), f((0, 0), (20, 4), (26, 13), (36, -8), (42, 7), (N, 0))))
    return dict(turn=turn, move=(.030*wig*S(w), y, z), feet=ft, wing=folded(L=dict(th=flap+3*wig*S(w)-gap, k=1-.72*flare), R=dict(th=flap*.9-3*wig*S(w)-gap, k=1-.66*flare)), breath=.6*S(TAU*2*t/N), lids=f((0, 0), (5, .22), (15, .28), (22, 0), (35, .1), (38.5, 1), (42, 0), (N, 0)))


def scared(s, t, N):
    f = lambda *k: kf(t, *k); hop = f((0, 0), (2.5, 1), (5.5, 0)); q1 = 1-s.top/27; cow = f((3, 0), (6, .35), (12, 1), (14, .94), (56, 1), (66, .35), (N, 0)); q = f((10, 0), (15, 1), (52, .9), (60, 0)); tr = q*S(TAU*14*t/FPS); tr2 = q*S(TAU*11.3*t/FPS+1); jolt = f((0, 0), (3, 1), (8, .25), (14, 0)); look = f((26, 0), (30, 1), (39, .95), (43, -.55), (50, -.5), (56, 0))
    step = lambda a: max(0., S(np.pi*np.clip((t-a)/5, 0, 1)))*.07; ft = {n: ((-.02*cow, .16*hop+step(a), -.10*f((0, 0), (5, 1), (a, 1), (a+5, 0))-(.06*cow if n[0] == 'h' else -.10*cow)), 14*hop, 0) for n, a in zip(FEET, (58, 62, 64, 68))}
    turn = mix(s.chain(['pelvis'], X, -10*jolt+4*cow), s.chain(s.sp, X, -9*jolt+9*cow), s.chain(s.sp, Y, 1.2*tr+4*look), s.chain(['pelvis'], Z, 1.0*tr2), s.chain(s.nk, X, -26*jolt*(.4+.6*q1)+24*cow), s.chain(s.nk, Y, 14*look+1.0*tr2),
               {'head': rot(X, 8*jolt-15*cow+1.0*tr) @ rot(Y, 13*look) @ rot(Z, 7*look+1.0*tr2), 'jaw': rot(X, f((0, 0), (2.5, 22), (7, 15), (13, 3), (30, 5), (52, 3), (N, 0)))}, s.tail(lambda x: 5.0*cow*(.6+.8*x)+1.0*tr*x, lambda x: 2.5*jolt*(1-x)), s.frills(-20*jolt*q1+26*cow+2*tr, -8*cow+8*jolt, 10*bump(t, 29, 40)))
    return dict(turn=turn, move=(0, .15*hop-.43*cow+.010*bump(t, 40, 50), -.07*f((0, 0), (5, 1), (58, 1), (N, 0))), feet=ft, wing=folded(th=16*jolt*q1-9*cow+.3*s.top*cow+1.2*tr, sw=(5-.7*s.top)*cow, k=1-.60*jolt*q1), breath=.8*S(TAU*t/FPS*2.6)*max(q, .3), lids=max(f((0, 0), (2, 0), (6, .15), (13, .42), (28, .30), (31, 0), (50, .05), (55, .3), (64, 0), (N, 0)), bump(t, 7, 12), bump(t, 40, 44)), lay=.92*cow**3, sweep=lambda x: 125*cow*ease(x*1.15))


def whine(s, t, N):
    f = lambda *k: kf(t, *k); inh = f((0, 0), (5, .15), (14, 1), (18, .9), (34, .55), (46, 0), (N, 0)); cry = f((14, 0), (18, 1), (24, .55), (30, .95), (38, .5), (44, 0)); sink = f((14, 0), (30, .7), (44, 1), (50, .8), (N, 0)); sigh = f((44, 0), (49, 1), (56, .3), (N, 0)); vib = cry*S(TAU*7*t/FPS); th = lambda a: f((a-6, 0), (a-1.5, 1), (a, 0), (a+2.5, .22), (a+5, 0)) if a-6 < t < a+5 else 0.; tilt = f((0, 0), (12, 1), (28, .8), (36, -.6), (46, -.5), (N, 0))
    turn = mix(s.chain(['pelvis'], X, -3*inh+4*sink), s.chain(['pelvis'], Z, 1.8*tilt), s.chain(s.sp, X, -5*inh+7*sink), s.chain(s.nk, X, -27*inh+15*sink+5*sigh), s.chain(s.nk, Y, 6*tilt), {'head': rot(X, 3*inh-2*sink+7*sigh+.8*vib) @ rot(Z, 12*tilt), 'jaw': rot(X, f((0, 0), (10, 2), (14, 3), (18, 18), (24, 9), (30, 15), (38, 7), (44, 0), (49, 4), (55, 0), (N, 0))+.8*vib)},
               s.tail(lambda x: (.6+1.2*x)*S(TAU*t/N-2*x), lambda x: 0.), s.frills(8*inh+17*sink-3*sigh, -5*inh-9*sink))
    ft = {'hand_R': ((0, .09*bump(t, 24, 33), .05*bump(t, 24, 33)), 26*bump(t, 25, 33), 0)}
    return dict(turn=turn, move=(-.02*tilt, .02*inh-.13*sink-.03*sigh, -.03*sink), feet=ft, wing=folded(sw=-.4*s.top*f((0, 0), (14, 1), (44, 1), (N, 0)), th=(s.top*.3-9)*f((0, 0), (14, 1), (44, 1.2), (N, 0))+.7*vib, k=1-.12*f((0, 0), (14, 1), (44, 1), (N, 0))), breath=1.8*inh-1.4*sink*(1-sigh)+.8*sigh, lids=f((0, 0), (12, .05), (18, .32), (26, .22), (33, .32), (42, .30), (46.5, 1), (51, 1), (56, .1), (N, 0)), lay=.95, sweep=lambda x: 16*S(TAU*t/N-1.5*x)*x, lift=lambda x: .62*x*(th(22)+.85*th(38)))


def sniff(s, t, N):
    f = lambda *k: kf(t, *k); u = t/N; go = f((0, 0), (6, 1), (44, 1), (N, 0)); b = sum(bump(t, a, a+9) for a in (5, 21, 37)); bob = b*S(TAU*8*(t-5)/FPS); bt = sum(bump(t-4, a, a+9) for a in (5, 21, 37))*S(TAU*4*(t-9)/FPS); g = TAU*u; x8, y8 = S(g), S(2*g); paw = bump(t, 13, 23)
    turn = mix(s.chain(['pelvis'], X, 7*go), s.chain(['pelvis'], Y, -2*x8*go), s.chain(s.sp, X, 9*go), s.chain(s.sp, Y, 3*x8*go), s.chain(s.nk, X, 21*go+4*y8*go, np.linspace(1.4, .6, len(s.nk))), s.chain(s.nk, Y, 15*x8*go), {'head': rot(X, 1*go+2.6*bob-3*y8*go) @ rot(Y, 5*S(g-.5)*go) @ rot(Z, -7*S(g-.7)*go), 'jaw': rot(X, 1.2*b+1.0*bob)},
               s.tail(lambda x: (.5+1.3*x)*S(g-2*x)+2.6*x*x*bt, lambda x: 1.9*go*(1-x)+.5*S(2*g-2*x)), s.frills(-6*go+3*b, 3*go, 9*bump(t, 29, 35)), {n: rot(X, 7*bob) for n in s.n if n.startswith('nostril')})
    return dict(turn=turn, move=(.02*x8*go, -.10*go+.006*bob, .09*go), feet={'hand_L': ((0, .10*paw, .10*f((13, 0), (22, 1), (42, 1), (48, 0))+0), 25*paw, 0) if t < 30 else ((0, .07*bump(t, 41, 49), .10*f((41, 1), (48, 0))), 20*bump(t, 41, 48), 0)}, wing=folded(th=3*go+1.5*S(g-.6)), breath=1.1*b*S(TAU*8*(t-5)/FPS)+.5*go, lids=max(.28*b, bump(t, 15, 20)))


def sit(s, t, N):
    f = lambda *k: kf(t, *k); u = t/N; br = -C(TAU*u); late = -C(TAU*(u-4/N)); yaw = f((0, 0), (50, 0), (60, 1), (70, 1), (82, 0), (N, 0)); chest = f((0, 0), (46, 0), (57, 0), (65, 1), (74, .9), (86, 0), (N, 0)); flick = bump(t, 52, 57)-.6*bump(t, 56, 61); sw = S(TAU*u)
    turn = mix(s.chain(['pelvis'], X, -37+s.bow+.7*br), s.chain(['pelvis'], Z, 2.5+1.0*sw), s.chain(s.sp, X, 9-1.6*br), s.chain(s.sp, Y, 3*chest), s.chain(s.nk, X, 12-.7*s.bow-2.0*late), s.chain(s.nk, Y, 9*yaw), {'head': rot(X, 13+1.6*late) @ rot(Y, 8*yaw) @ rot(Z, -2.5+6*chest)}, s.tail(lambda x: 0.), s.frills(3*late-6*flick, -2, 20*flick))
    ft = dict(foot_L=((.13, 0, .30), 0, 16), foot_R=((.17, 0, .25), 0, 22), hand_L=((-.03, 0, -.03), 0, 0), hand_R=((-.03, 0, .03), 0, 0))
    return dict(turn=turn, move=(.02*sw, -.50+.008*br, -.04), feet=ft, wing=folded(th=1.5*late+.5*s.top, sw=-.6*s.top), breath=1.2*br, lids=max(bump(t, 20, 25), bump(t, 48, 52), bump(t, 84, 88), .10), lay=1., sweep=lambda x: 125*ease(.12+x)-8*x*x*max(0., S(TAU*2*u-2*x)))


ADULT = dict(dive=(42, dive), hover=(42, hover), bank_l=(48, bank(1)), bank_r=(48, bank(-1))); HATCH = dict(pounce=(52, pounce), scared=(75, scared), whine=(64, whine), sniff=(50, sniff), sit=(90, sit)); ONCE = ('scared',)


def frames(s, name):
    """world matrices and eyelid closure of every key"""
    N, fn = (ADULT if s.adult else HATCH)[name]; sp = [fn(s, float(t), N) for t in range(N+1)]; h = s.ix['head']
    if 'still' in sp[0]:                                               # head almost still in the world: the neck takes the beat out
        lo, hi = s.nk[:len(s.nk)//2], s.nk[len(s.nk)//2:]; R0 = rot(X, sp[0]['nose']); flat = s.open; G0 = s.clip('glide', 0)[h, :3, :3] @ s.rest[h, :3, :3].T; back = -31.
        def go(k, a): q = {**sp[k], 'turn': {**sp[k]['turn'], **s.chain(lo, X, a[0]), **s.chain(hi, X, a[1])}, 'head': (R0 @ G0, .93)}; return s.build(**q)
        if s.top: return np.stack([go(k, a) for k, a in enumerate(s.neck)]), np.zeros(N+1)      # moving the wings does not move the neck
        a0 = np.array([8., 24.]); s.neck = []; W = [go(k, a0) for k in range(N+1)]; p = np.array([w[h, :3, 3] for w in W]); mean = p[:-1].mean(0); out = []
        for k in range(N+1):
            a = a0.copy(); goal = mean+(1-sp[k]['still'])*(p[k]-mean)
            for _ in range(5):
                r = lambda b: (go(k, b)[h, :3, 3]-goal)[1:]/s.size; e = r(a); J = np.stack([(r(a+d)-e)/2 for d in np.eye(2)*2], 1); a = np.clip(a-np.linalg.solve(J.T @ J+3e-6*np.eye(2), J.T @ e+3e-7*(a-a0)), a0-32, a0+32)
            out.append(go(k, a)); s.neck.append(a)
        s.neck[-1] = s.neck[0]; W = out
    elif s.adult: W = [s.build(**q) for q in sp]
    else:                                                              # belly and chin stay on top of the floor; a sitting rump rests on it
        def low(w, part): return float(skin(part, w @ s.G.ibm)[:, 1].min()-s.g0)/s.U
        torso = np.array([not n.startswith(('tail', 'wing', 'foot', 'toe', 'claw', 'hand', 'ball')) for n in s.n])[s.dom]; cut = lambda v: {k: s.m[k][v] for k in ('P', 'J', 'W')}; m = cut(torso); b0 = min(0., low(s.rest, m)); rad = dict(s.rad); T = {n: cut(s.dom == s.ix[n]) for n in s.tl if (s.dom == s.ix[n]).any()}
        paw = {a+q: cut(np.array([n[-1] == q and n.startswith((a, 'ball', 'toe_'+b, 'claw_'+b) if b == 'hind' else (a, 'toe_'+b, 'claw_'+b)) for n in s.n])[s.dom]) for a, b in (('hand_', 'front'), ('foot_', 'hind')) for q in 'LR'}; base = {n: low(s.rest, v) for n, v in paw.items()}
        for _ in range(4):
            W = [s.build(**q) for q in sp]; y = b0-np.array([low(w, m) for w in W]); y = np.full(len(y), y[:-1].mean()) if name == 'sit' else np.maximum(y, 0); y = y if name == 'sit' else gaussian_filter1d(maximum_filter1d(y, 5), 1.5); y[-1] = y[0]
            for n, v in T.items():
                sink = max(0., -.004-max(-9., min(low(w, v)*s.U/s.size for w, q in zip(W, sp) if q.get('lay', 0) > .8)))*s.size if any(q.get('lay', 0) > .8 for q in sp) else 0
                s.rad[n] += sink; j = s.tl.index(n); s.rad[s.tl[max(j-1, 0)]] += sink*(sink > .01*s.size and j > 0)      # a deep joint: its own start has to come up too
            for w, q in zip(W, sp):                                    # a pitched paw stands on its toes, not in the floor
                q['feet'] = {n: ((o[0], o[1]+max(0., base[n]-low(w, paw[n])), o[2]), a, b) for n, (o, a, b) in {**{n: ((0, 0, 0), 0, 0) for n in FEET}, **q['feet']}.items()}
            for q, d in zip(sp, y): q['move'] = (q['move'][0], q['move'][1]+d, q['move'][2])
        wg = cut(np.array([n.startswith('wing') for n in s.n])[s.dom]); W = [s.build(**q) for q in sp]
        if name == 'sit' and s.bow < 28 and max(low(w, paw[n])-base[n] for w in W for n in ('hand_L', 'hand_R')) > .02: s.bow += 4; s.rad = rad; return frames(s, name)      # short front legs: lean forward until the paws reach the floor
        if name == 'pounce' and s.hike < 4 and min(low(w, v) for w in W for v in T.values())*s.U/s.size < -.005: s.hike += .25; s.rad = rad; return frames(s, name)      # big tail fin: the whole tail arches up in the jump and the slap
        while s.up < 60 and min(low(w, wg) for w in W[::3]) < .03: s.up += 4; W = [s.build(**q) for q in sp]     # big wings: carried higher, tips off the floor
        s.rad = rad; s.up = 0.
    W = np.stack(W)
    if name not in ONCE: assert np.abs(W[0]-W[-1]).max() < 1e-6*max(1, s.size), (name, 'loop', np.abs(W[0]-W[-1]).max()); W[-1] = W[0]
    return W, np.clip([q.get('lids', 0.) for q in sp], 0, 1)


def add(src, dst, only=None):
    G = GlbRig(src); s = Act(G, '_adult' in pathlib.Path(src).name); s.lod = wing_hits.parts(G); g, b = read(src); b = bytearray(b); par = np.array(s.par); ks = par >= 0; body = np.array([not s.n[j].startswith('wing') for j in s.dom]); rep = []; sock = G.parent.get(G.joints[0]); r0 = G.world()[G.joints[0]] if sock is None else np.linalg.inv(G.world()[sock]) @ G.world()[G.joints[0]]; assert np.allclose(r0, s.rest[0], atol=1e-4), 'root node is not at its rest place'
    old = {a['name'] for a in g['animations']}
    for name in only or (ADULT if s.adult else HATCH):
        s.top = 0.; W, lids = frames(s, name)
        hit = lambda w: sum(wing_hits.touch(s.lod, x @ G.ibm) for x in w); best = hit(W), 0., W, lids                  # wings pass horns, thighs and tail: s.top moves them away (each clip says how) until nothing touches
        while best[0] and s.top < (42 if s.adult else 27): s.top += 3; W, lids = frames(s, name); best = min(best, (hit(W), s.top, W, lids), key=lambda q: q[:2])
        if best[0] or best[1]: rep.append(f'{name} wing moved {best[1]:.0f} deg, touching edges per frame {best[0]/len(W):.1f}')
        W, lids = best[2:]
        n = len(W); low = [skin(s.m, w @ G.ibm)[:, 1]-s.g0 for w in W[::3]]; rep.append(f'{name} lowest body {min(v[body].min() for v in low)/s.size*100:+.1f} wing {min(v[~body].min() for v in low)/s.size*100:+.1f} % of size'); g['animations'] = [a for a in g['animations'] if a['name'] != name]
        inv = np.linalg.inv(W); L = W.copy(); L[:, ks] = inv[:, par[ks]] @ W[:, ks]; ti = add_acc(g, b, (np.arange(n)/FPS).astype(np.float32)[:, None], 5126, 'SCALAR', True, None); an = dict(name=name, channels=[], samplers=[])
        for i, j in enumerate(G.joints):
            sc = None
            if i in s.eyes:                                            # lids: the same path as the blink clip (rotation, flattening, sinking eyeball)
                a, c = s.lid0[i], s.lid1[i]; sa, sc1 = np.linalg.norm(a[:3, :3], axis=0), np.linalg.norm(c[:3, :3], axis=0); Ra, Rc = a[:3, :3]/sa, c[:3, :3]/sc1; q = np.stack([Q.from_matrix(Ra @ part(Ra.T @ Rc, k)).as_quat() for k in lids]).astype(np.float32); t = (a[:3, 3]+(c[:3, 3]-a[:3, 3])*lids[:, None]).astype(np.float32); sc = (sa+(sc1-sa)*lids[:, None]).astype(np.float32)
            else: q = Q.from_matrix(L[:, i, :3, :3]).as_quat().astype(np.float32); t = L[:, i, :3, 3].astype(np.float32)
            for k in range(1, n): q[k] *= -1 if q[k] @ q[k-1] < 0 else 1
            tr = np.array(g['nodes'][j].get('translation', [0, 0, 0]))
            for pa, v, ty, need in (('rotation', q, 'VEC4', True), ('translation', t, 'VEC3', np.abs(t-tr).max() > 1e-5), ('scale', sc, 'VEC3', sc is not None and np.abs(sc-1).max() > 1e-4)):
                if need: an['channels'].append(dict(sampler=len(an['samplers']), target=dict(node=j, path=pa))); an['samplers'].append(dict(input=ti, output=add_acc(g, b, v, 5126, ty, target=None), interpolation='LINEAR'))
        g['animations'].append(an)
    assert old <= {a['name'] for a in g['animations']}; pathlib.Path(dst).parent.mkdir(parents=True, exist_ok=True); write(dst, g, compact(g, bytes(b), {})); print(pathlib.Path(src).name, '|', '; '.join(rep), flush=True)


def test():
    u = np.linspace(0, 1, 401); b = beat(u); assert abs(b[0]-1) < 1e-9 and abs(b[-1]-1) < 1e-9 and abs(u[b.argmin()]-DOWN) < .01 and (np.diff(b[:140]) < 0).all() and (np.diff(b[160:]) > 0).all(); R = rot(X+Y, 70); assert np.allclose(part(R, .5) @ part(R, .5), R); print('ok')


if __name__ == '__main__': test() if '--test' in sys.argv else add(sys.argv[1], sys.argv[2], sys.argv[3].split(',') if len(sys.argv) > 3 else None)
