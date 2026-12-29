"""Lively hatchling clips written into a finished game GLB: idle, walk, run, tail_wag (= play: bow, wiggle, hop) and an overlay for wing_flap_loop.
Feet are solved with two-bone IK against the floor, everything soft follows late (ears, tail, head). Wings keep the motion of the clip that is in the file,
so run it on a file that still has the pipeline clips.      usage: py cute_clips.py <in.glb> <out.glb> [--unfold .5]
--unfold k: keep only that share of the wrist and finger folding (membrane crumples when the source folds too far)"""
import sys, argparse, numpy as np
from scipy.spatial.transform import Rotation as Q
from rigposes import Poser, rot, unit, X, Y, Z
from glbskin import GlbRig
from mh_common import read, write, add_acc
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]/'dragonpipe_adult'))
from adult_eyes import compact
TAU = 2*np.pi; S, C = np.sin, np.cos
ease = lambda t: (lambda t: t*t*(3-2*t))(np.clip(t, 0, 1))
def plat(u, a, b, c, d): return ease((u-a)/(b-a))*(1-ease((u-c)/(d-c)))
def bump(u, a, b): return plat(u, a, a+(b-a)*.35, b-(b-a)*.35, b)
def power(R, k): return Q.from_rotvec(Q.from_matrix(R).as_rotvec()*k).as_matrix()


class Cute(Poser):
    def __init__(s, G):
        super().__init__(G); s.g0 = s.H[s.ix['root'], 1]; s.U = s.H[s.ix['pelvis'], 1]-s.g0; f = lambda p: sorted(n for n in s.n if n.startswith(p) and n[-1].isdigit()); s.sp, s.nk, s.tl = f('spine_'), f('neck_'), f('tail_')
        L = s.base('blink', .18); s.lid = {i: L[i] for i, n in enumerate(s.n) if n.startswith('eyelid')}
        z = lambda c, n: np.array([G.world(c, t)[G.joints[s.ix[n]]][2, 3] for t in np.linspace(0, G.duration(c), 24)]); s.stride = {c: float(np.mean([np.ptp(z(c, 'hand_'+q)) for q in 'LR'])) for c in ('walk', 'run')}      # same ground speed as before

    def base(s, clip, t):
        """world-axis rotation of every bone relative to its parent in an existing clip"""
        W = s.G.world(clip, t); A = np.stack([W[j][:3, :3] @ s.rest[i, :3, :3].T for i, j in enumerate(s.G.joints)]); return np.stack([A[s.par[i]].T @ A[i] if s.par[i] >= 0 else A[i] for i in range(len(A))])

    def build(s, turn, base, feet=None, move=(0, 0, 0), breath=0., lids=0.):
        """turn {bone: R} on top of base for wings, instead of it for the body; feet {bone: (offset, pitch, yaw)} or None = legs from base + turn"""
        H = s.H; n = len(s.n); A = np.zeros((n, 3, 3)); P = np.zeros((n, 3)); fix = {}
        for i, nm in enumerate(s.n):
            p = s.par[i]; par = A[p] if p >= 0 else np.eye(3); q = P[p]+par @ (H[i]-H[p]) if p >= 0 else H[i].copy(); w = nm.startswith('wing_'); leg = nm.startswith(('upperarm', 'forearm', 'hand', 'thigh', 'shin', 'foot', 'ball', 'toe', 'claw')); d = np.eye(3)
            if base is not None and (w or leg and feet is None): d = base[i]
            if nm in turn: d = turn[nm] @ d
            if i in s.lid and lids: d = power(s.lid[i], lids)
            a = par @ d
            if nm == 'pelvis': q = q+np.array(move)*s.U
            if nm == 'chest_breath': q = q+a @ np.array([0, -.012, .012])*s.U*breath
            if nm == 'belly_breath': q = q+a @ np.array([0, -.008, 0])*s.U*breath
            if feet and nm[:-2] in ('upperarm', 'thigh'):
                sd = nm[-1]; m, f = (s.ix[k+sd] for k in (('forearm_', 'hand_') if nm[0] == 'u' else ('shin_', 'foot_'))); off, pitch, yaw = feet.get(s.n[f], ((0, 0, 0), 0, 0)); T = H[f]+np.array(off)*s.U; l1, l2 = np.linalg.norm(H[m]-H[i]), np.linalg.norm(H[f]-H[m])
                v = T-q; D = np.linalg.norm(v); u = v/D; r = np.clip(D, abs(l1-l2)*1.02, (l1+l2)*.998); c = (l1*l1-l2*l2+r*r)/(2*r); ax = unit(H[f]-H[i]); k = H[m]-H[i]; k = par @ (k-ax*(k @ ax)); k = k-u*(k @ u); M = q+u*c+unit(k)*np.sqrt(max(0, l1*l1-c*c)); E = q+u*r
                b0 = lambda a0, a1, k0, k1: np.stack([a1, unit(k1-a1*(k1 @ a1)), np.cross(a1, unit(k1-a1*(k1 @ a1)))], 1) @ np.stack([a0, unit(k0-a0*(k0 @ a0)), np.cross(a0, unit(k0-a0*(k0 @ a0)))]); kr = H[m]-H[i]; kr = kr-ax*(kr @ ax)
                a = b0(unit(H[m]-H[i]), unit(M-q), kr, k); fix[m] = (M, b0(unit(H[f]-H[m]), unit(E-M), kr, k)); fix[f] = (E, rot(Y, yaw) @ rot(X, pitch))
            if i in fix: q, a = fix[i]
            A[i], P[i] = a, q
        W = np.tile(np.eye(4), (n, 1, 1)); W[:, :3, :3] = A @ s.rest[:, :3, :3]; W[:, :3, 3] = P; return W

    # ---- body helpers: total angle spread along a chain
    def chain(s, names, ax, deg, w=None):
        w = np.ones(len(names)) if w is None else np.asarray(w, float); return {n: rot(ax, float(d)) for n, d in zip(names, np.broadcast_to(deg, len(names))*w/w.sum())}

    def tail(s, fn_yaw, fn_x):
        N = len(s.tl); return {n: rot(Y, float(fn_yaw(i/N))) @ rot(X, float(fn_x(i/N))) for i, n in enumerate(s.tl)}

    def ears(s, fold, lift=0., one=0.):
        return {n: rot(Z, (1 if n[-1] == 'L' else -1)*(lift+(one if n[-1] == 'L' else 0))) @ rot(X, fold) for n in s.n if n.startswith('ear')}


def mix(*ds):
    o = {}
    for d in ds:
        for k, v in d.items(): o[k] = v @ o[k] if k in o else v
    return o


def gait(s, u, stride, lift, duty, ph, droop):
    out = {}
    for n, p in ph.items():
        p = (u+p) % 1
        if p < duty: z, y, a = stride*(.5-p/duty), 0, 0
        else: q = (p-duty)/(1-duty); z = stride*(-.5+ease(q)); y = lift*S(np.pi*q)**.8; a = droop*S(TAU*q*.75)*(1-q*.4) if q < .67 else -.25*droop*S(np.pi*(q-.67)/.33)
        out[n] = ((0, y, z/s.U), a, 0)
    return out


def wing(sgdeg): return {'wing_upperarm_'+q: rot(Z, sg*sgdeg) for q, sg in (('L', 1), ('R', -1))}


def idle(s, u):
    f = TAU*u; tilt = bump(u-.02, .10, .42)-.75*bump(u-.02, .52, .86); look = 13*bump(u, .08, .42)-20*bump(u, .5, .86); paw = bump(u, .60, .80); shiver = bump(u, .43, .55)*S(TAU*18*u)
    t = mix(s.chain(['pelvis'], Z, 1.6*S(f)+1.5*paw), s.chain(['pelvis'], Y, 2.2*S(f-.3)+1.5*shiver), s.chain(s.sp, Y, -2*S(f)), s.chain(s.sp, X, -1.2*S(2*f)),
            s.chain(s.nk, Y, .45*look), s.chain(s.nk, X, 2.5*S(2*f-.5)-3*bump(u, .1, .4)), {'head': rot(Y, .55*look) @ rot(Z, 15*tilt) @ rot(X, 2.5*S(2*f-.9)-5*bump(u, .55, .82)+1.5*shiver)},
            s.tail(lambda x: (1.1+2.0*x)*S(2*f-3.0*x), lambda x: .5*(1-x)+1.0*x*S(f-2*x)), s.ears(4*S(2*f-1.2), -5*abs(tilt), 14*bump(u, .29, .36)-9*bump(u, .35, .42)), wing(2*S(2*f-.4)+7*bump(u, .42, .56)))
    return dict(turn=t, feet={'hand_L': ((.01, .15*paw+.03*paw*S(TAU*6*u), .10*paw), 34*paw, 0)}, move=(.022*S(f)-.02*paw, -.012-.012*C(2*f), 0), breath=S(2*f), lids=max(bump(u, .455, .495), bump(u, .50, .54), bump(u, .90, .94)))


def walk(s, u):
    f = TAU*u; ph = dict(hand_L=0., foot_R=.06, hand_R=.5, foot_L=.56)
    t = mix(s.chain(['pelvis'], Z, 5.5*S(f+.4)), s.chain(['pelvis'], Y, 5*S(f)), s.chain(['pelvis'], X, 1.8*C(2*f)), s.chain(s.sp, Y, -7*S(f)), s.chain(s.sp, Z, -4*S(f+.2)),
            s.chain(s.nk, X, 5*C(2*f-.7)-4), s.chain(s.nk, Z, -2.5*S(f)), {'head': rot(Z, 5*S(f-.8)) @ rot(X, 4.5*C(2*f-1.3)+3) @ rot(Y, 2*S(f))},
            s.tail(lambda x: (1.3+2.4*x)*S(f+np.pi-2.6*x), lambda x: 1.8*(1-x)+1.2*C(2*f-1.5-2*x)), s.ears(9*C(2*f-1.8), 4*C(2*f-1.8)), wing(3*C(2*f-.9)))
    return dict(turn=t, feet=gait(s, u, s.stride['walk'], .20, .60, ph, 40), move=(-.03*S(f+.4), -.03-.028*C(2*f-.35), 0), breath=S(2*f))


def run(s, u):
    f = TAU*u; ph = dict(hand_L=.0, hand_R=.09, foot_L=.50, foot_R=.57); air = max(0., S(f+.5))
    t = mix(s.chain(['pelvis'], X, 9*C(f-.2)), s.chain(['pelvis'], Z, 2.5*S(f)), s.chain(s.sp, X, -13*C(f+.15)), s.chain(s.nk, X, 9*C(f-.5)-5), {'head': rot(X, -5*C(f-.7)+3) @ rot(Z, 3*S(f-.6))},
            s.tail(lambda x: (.6+1.5*x)*S(f-2.2*x), lambda x: 2.6*(1-x)-1.9*C(f-1.0-2.4*x)), s.ears(-12+12*C(f-1.4), -6), wing(4*C(f-.8)))
    return dict(turn=t, feet=gait(s, u, s.stride['run'], .26, .42, ph, 48), move=(0, -.05+.10*air, 0), breath=S(2*f))


def play(s, u):
    bow = plat(u, .04, .16, .52, .60); hop = np.clip((u-.62)/.17, 0, 1); hop = S(np.pi*hop); crouch = bump(u, .55, .645)+.9*bump(u, .77, .90); w = TAU*7*u; wig = bow*S(w); ears = S(np.pi*np.clip((u-.68)/.2, 0, 1))
    t = mix(s.chain(['pelvis'], X, 13*bow-7*hop+3*crouch), s.chain(['pelvis'], Y, 7*wig), s.chain(['pelvis'], Z, -3.5*wig), s.chain(s.sp, X, 8*bow+3*hop), s.chain(s.sp, Y, -8*bow*S(w-.4)), s.chain(s.nk, X, -30*bow-8*hop+7*crouch), s.chain(s.nk, Y, 6*bow*S(TAU*2*u)),
            {'head': rot(X, 4*bow-6*hop+5*crouch) @ rot(Z, 13*bow*S(TAU*2*u-.4)+5*hop), 'jaw': rot(X, 9*bow+13*hop)},
            s.tail(lambda x: (1.6+3.4*x)*(bow+.35*(1-bow))*S(w-3.2*x), lambda x: 3.0*bow*(1-.6*x)-1.5*hop*(1-x)+2.0*crouch*x), s.ears(-7*bow+16*crouch-14*ears, 8*bow+10*ears), wing(3*bow+3*wig+15*hop-5*crouch))
    ft = {n: ((0, .34*hop*(1 if n[0] == 'h' else .9), .30*bow if n[0] == 'h' else -.02*hop), 26*hop, 0) for n in ('hand_L', 'hand_R', 'foot_L', 'foot_R')}
    pat = max(0., S(TAU*6*(u-.2)))*plat(u, .22, .28, .42, .48); ft['hand_R'] = ((0, .11*pat, .30*bow), 20*pat, 0)
    return dict(turn=t, feet=ft, move=(0, -.05*bow+.36*hop-.13*crouch, .06*bow), breath=S(TAU*4*u), lids=.55*bump(u, .58, .64)+bump(u, .92, .97))


def flap(s, u):
    f = TAU*u; up = -C(f-.75)                                             # the body answers the down stroke a little late
    t = mix(s.chain(['pelvis'], X, -5+3.5*C(f-.4)), s.chain(s.sp, X, -3*C(f-.7)), s.chain(s.nk, X, -4*C(f-1.0)+2), {'head': rot(X, 4*C(f-1.3)) @ rot(Z, 3.5*S(f))}, s.tail(lambda x: (.5+1.6*x)*S(f-2.5*x), lambda x: 1.0*(1-x)+1.9*C(f-1.2-2.2*x)), s.ears(11*C(f-1.5), 5*C(f-1.5)),
            {n: rot(X, a*S(f+p)) for n, a, p in (('upperarm_L', 9, 0), ('upperarm_R', 9, np.pi), ('forearm_L', 12, -.6), ('forearm_R', 12, np.pi-.6), ('thigh_L', 10, np.pi), ('thigh_R', 10, 0), ('shin_L', 13, np.pi-.6), ('shin_R', 13, -.6), ('hand_L', 14, -1.2), ('hand_R', 14, np.pi-1.2), ('foot_L', 14, np.pi-1.2), ('foot_R', 14, -1.2))})
    return dict(turn=t, move=(0, s.fly+.055*up, 0), breath=S(f))


CLIPS = dict(idle=(121, 4.0, idle), walk=(33, 1.0, walk), run=(21, .6, run), tail_wag=(79, 2.6, play), wing_flap_loop=(25, .8, flap))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('src'); ap.add_argument('dst'); ap.add_argument('--unfold', type=float, default=1.); o = ap.parse_args(); G = GlbRig(o.src); s = Cute(G); g, b = read(o.src); b = bytearray(b); par = np.array(s.par); rep = []
    m = next(v for k, v in G.meshes.items() if k.endswith('LOD2')); body = np.flatnonzero(np.array([not s.n[j].startswith(('tail', 'wing')) for j in m['J'][np.arange(len(m['P'])), m['W'].argmax(1)]])); pj = G.joints[s.ix['pelvis']]; s.fly = float(np.mean([G.world('wing_flap_loop', t)[pj][1, 3] for t in np.linspace(0, .8, 9)])-s.H[s.ix['pelvis'], 1])/s.U
    for name, (n, dur, fn) in CLIPS.items():
        u = np.linspace(0, 1, n); d0 = G.duration(name); W = []
        for k in range(n):
            B = s.base(name, u[k]*d0)
            if o.unfold != 1:
                for i, q in enumerate(s.n):
                    if q.startswith(('wing_hand', 'wing_finger', 'wing_membrane')): B[i] = power(B[i], o.unfold)
            W.append(s.build(base=B, **fn(s, u[k])))
        W = np.stack(W); W[-1] = W[0]                                      # exact loop
        low = [float(np.einsum('vkij,vj->vki', (w @ G.ibm)[m['J'][body]][..., :3, :], np.c_[m['P'][body], np.ones(len(body))]).transpose(0, 2, 1).__matmul__(m['W'][body][..., None])[..., 0][:, 1].min()-s.g0) for w in W[::max(1, n//16)]]; rep.append(f'{name} lowest {min(low)*1000:+.0f}..{max(low)*1000:+.0f} mm')
        inv = np.linalg.inv(W); L = W.copy(); ks = par >= 0; L[:, ks] = inv[:, par[ks]] @ W[:, ks]; an = next(a for a in g['animations'] if a['name'] == name); ti = add_acc(g, b, np.linspace(0, dur, n).astype(np.float32)[:, None], 5126, 'SCALAR', True, None); an['channels'], an['samplers'] = [], []
        for i, j in enumerate(G.joints):
            q = Q.from_matrix(L[:, i, :3, :3]).as_quat().astype(np.float32)
            for k in range(1, n): q[k] *= -1 if q[k] @ q[k-1] < 0 else 1
            t = L[:, i, :3, 3].astype(np.float32); tr = np.array(g['nodes'][j].get('translation', [0, 0, 0]))
            for pa, v, ty, need in (('rotation', q, 'VEC4', True), ('translation', t, 'VEC3', np.abs(t-tr).max() > 1e-5)):
                if need: an['channels'].append(dict(sampler=len(an['samplers']), target=dict(node=j, path=pa))); an['samplers'].append(dict(input=ti, output=add_acc(g, b, v, 5126, ty, target=None), interpolation='LINEAR'))
    write(o.dst, g, compact(g, bytes(b), {})); print(o.src.split('/')[-1], '|', '; '.join(rep))


if __name__ == '__main__': main()
