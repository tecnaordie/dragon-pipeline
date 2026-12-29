"""Legs of a resting adult. A sitting or lying quadruped puts its whole hind foot on the floor: hock low behind, metatarsal nearly flat, toes flat, knee forward beside the flank.
(Keeping the metatarsal upright as in the standing pose lifts the hock above the hip and pushes the knee through the belly.)
Leg bones turn with the bend plane of their limb exactly as in the standing pose, so the skin is never wrung round a bone."""
import numpy as np
from rigposes import rot, unit, between, X, Y
TOL, KNEE = .02, 30.          # how far the soft heel may press into the floor (share of size), tightest knee in degrees
LEGS = [(a+q, b+q, c+q, 1 if q == 'L' else -1) for a, b, c in (('upperarm_', 'forearm_', 'hand_'), ('thigh_', 'shin_', 'foot_')) for q in 'LR']


def fr(d, n): d = unit(d); return np.stack([d, n, np.cross(d, n)], 1)


def limb(ix, W, a, b, c):
    """bend of a limb in pose W: direction hip-paw, side the joint points to, turn of both bones inside the limb plane"""
    q, M, E = (W[ix[n], :3, 3] for n in (a, b, c)); u = unit(E-q); h = unit((M-q)-u*((M-q) @ u)); n = np.cross(u, h); return u, h, fr(M-q, n).T @ W[ix[a], :3, :3], fr(E-M, n).T @ W[ix[b], :3, :3]


class Legs:
    def __init__(s, P, idle, mesh):
        """P Poser, idle world matrices of the standing pose, mesh = one LOD of the model"""
        s.P, s.I, ix, H = P, idle, P.ix, P.H; s.g0 = H[ix['root'], 1]; s.ref = {a: limb(ix, idle, a, b, c) for a, b, c, _ in LEGS}; dom = mesh['J'][np.arange(len(mesh['P'])), mesh['W'].argmax(1)]; v = mesh['P'][np.isin(dom, [ix['foot_L'], ix['shin_L']])]; h = H[ix['foot_L']]
        s.size = float(np.ptp(mesh['P'], axis=0).max()); s.heel = float(h[2]-np.percentile(v[np.abs(v[:, 1]-h[1]) < .016*s.size, 2], 2)); s.U = H[ix['pelvis'], 1]-s.g0; s.core = {ix[n] for l in LEGS for n in l[:3]} | {ix['ball_L'], ix['ball_R']}
        m = np.isin(mesh['J'], [ix['foot_L'], ix['ball_L']]); m = (mesh['W']*m).sum(1) > .15; fv, fj, fw = mesh['P'][m], mesh['J'][m], mesh['W'][m]; Li = np.stack([np.linalg.inv(idle[p]) @ idle[i] if p >= 0 else idle[i] for i, p in enumerate(P.par)])
        for _ in range(8):                                                                       # thick hocks: raise the heel until the skin of the laid foot stays on the floor
            W = idle.copy(); W[:, 1, 3] -= .45*s.U; s.hind(W, 'L'); s.follow(W, Li); K = (W @ np.linalg.inv(P.rest))[fj, 1]; s.low = np.percentile((fw*(np.einsum('nkj,nj->nk', K[..., :3], fv)+K[..., 3])).sum(1), .5)-s.g0
            if s.low > -TOL*s.size: break
            s.heel += .8*(-TOL*s.size-s.low)

    def bones(s, W, a, b, M, E, h):
        """places joint M and end E of a limb with bend side h; both bones keep their standing turn in the bend plane"""
        i, j = s.P.ix[a], s.P.ix[b]; q = W[i, :3, 3]; u = unit(E-q); n = unit(np.cross(u, h)); _, _, A, B = s.ref[a]; W[i, :3, :3] = fr(M-q, n) @ A; W[j, :3, 3] = M; W[j, :3, :3] = fr(E-M, n) @ B

    def solve(s, W, a, b, c, T, h):
        """two-bone IK to T with the joint on side h; returns the reached end point and the miss"""
        H, ix = s.P.H, s.P.ix; q = W[ix[a], :3, 3]; l1, l2 = np.linalg.norm(H[ix[b]]-H[ix[a]]), np.linalg.norm(H[ix[c]]-H[ix[b]]); d = np.linalg.norm(T-q); r = np.clip(d, abs(l1-l2)*1.02, (l1+l2)*.999); u = (T-q)/d; h = unit(h-u*(h @ u)); k = (l1*l1-l2*l2+r*r)/(2*r); E = q+u*r
        s.bones(W, a, b, q+u*k+h*np.sqrt(max(0, l1*l1-k*k)), E, h); W[ix[c], :3, 3] = E; return E, abs(d-r)

    def follow(s, W, L):
        """toes, claws and helpers follow their leg bone, local matrices L"""
        for i, p in enumerate(s.P.par):
            n = i
            if i in s.core or p < 0: continue
            while n >= 0 and n not in s.core: n = s.P.par[n]
            if n >= 0: W[i] = W[p] @ L[i]

    def hind(s, W, q, yaw=0., out=.03, fwd=.0, toe=12., knee=(.35, .15, 1.), lift=0.):
        """flat hind foot under the hip of pose W, body heading yaw (degrees). out / fwd = place of the hock from the hip, share of the hip height"""
        ix = s.P.ix; sg = 1 if q == 'L' else -1; Yw = rot(Y, yaw); f, b = ix['foot_'+q], ix['ball_'+q]; hip = W[ix['thigh_'+q], :3, 3]; d0 = s.I[b, :3, 3]-s.I[f, :3, 3]; ln = np.linalg.norm(d0); yb = s.I[b, 1, 3]; yh = s.g0+.95*s.heel+lift*s.U
        dy = np.clip(yb-yh, -.6*ln, .6*ln); T = rot(Y, yaw+sg*toe); dirn = T @ np.array([0, dy, np.sqrt(ln*ln-dy*dy)]); hock = hip+Yw @ np.array([sg*out*s.U, 0, fwd*s.U]); hock[1] = yb-dy
        ix_ = s.P.H; l1, l2 = (np.linalg.norm(ix_[ix[y+q]]-ix_[ix[x+q]]) for x, y in (('thigh_', 'shin_'), ('shin_', 'foot_'))); dm = l1*l1+l2*l2-2*l1*l2*np.cos(np.radians(KNEE)); o = hock-hip; hz = np.hypot(o[0], o[2]); need = np.sqrt(max(0, dm-o[1]**2))
        if need > hz > 0: hock[[0, 2]] = hip[[0, 2]]+o[[0, 2]]*need/hz          # a knee folded tighter than KNEE squashes its skin: set the foot further from the hip
        s.solve(W, 'thigh_'+q, 'shin_'+q, 'foot_'+q, hock, Yw @ np.array([sg*knee[0], knee[1], knee[2]])); d1 = np.array([0, d0[1], np.hypot(d0[0], d0[2])*np.sign(d0[2])]); swing = np.degrees(np.arctan2(dirn[1], np.hypot(dirn[0], dirn[2]))-np.arctan2(d1[1], d1[2]))
        W[f, :3, :3] = T @ rot(X, -swing) @ s.I[f, :3, :3]; W[b, :3, 3] = W[f, :3, 3]+W[f, :3, :3] @ (np.linalg.inv(s.I[f]) @ s.I[b])[:3, 3]; W[b, :3, :3] = T @ s.I[b, :3, :3]

    def front(s, W, q, T, R, h): c = 'hand_'+q; s.solve(W, 'upperarm_'+q, 'forearm_'+q, c, T, h); W[s.P.ix[c], :3, :3] = R
