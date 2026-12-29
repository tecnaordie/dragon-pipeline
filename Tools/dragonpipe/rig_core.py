"""Rig maths shared by build / pose test / animation / export (numpy only).
Bone frame: Y = head->tail, X = reference axis (bone 'xref' or world X) orthogonalised, Z = X x Y.
The whole asset is placed by OFFSET so the root bone sits at the world origin (feet on y = 0)."""
import json, numpy as np
from mh_common import *

BONES = json.load(open(WORK / 'skeleton.json'))
names = [b['name'] for b in BONES]; NI = {n: i for i, n in enumerate(names)}; NB = len(names)
H = np.array([b['head'] for b in BONES]); T = np.array([b['tail'] for b in BONES])
par = [NI[b['parent']] if b['parent'] else -1 for b in BONES]
OFFSET = -H[NI['root']]          # asset translation: root bone -> world origin


def frame(i):
    y = T[i] - H[i]; y = y / np.linalg.norm(y)
    ref = np.array(BONES[i].get('xref', [1.0, 0, 0]), float)
    if abs(y @ ref) > 0.92: ref = np.array([0, 0, 1.0]) if abs(y[2]) < 0.9 else np.array([0, 1.0, 0])
    x = ref - (ref @ y) * y; x /= np.linalg.norm(x); z = np.cross(x, y)
    M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, y, z, H[i]; return M


REST = np.array([frame(i) for i in range(NB)])
LOCAL = np.array([np.linalg.inv(REST[par[i]]) @ REST[i] if par[i] >= 0 else REST[i] for i in range(NB)])


def quat(R):
    m = R; tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = np.sqrt(tr + 1) * 2; q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, s / 4]
    else:
        i = int(np.argmax([m[0, 0], m[1, 1], m[2, 2]]))
        if i == 0: s = np.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2]) * 2; q = [s / 4, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
        elif i == 1: s = np.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2]) * 2; q = [(m[0, 1] + m[1, 0]) / s, s / 4, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
        else: s = np.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1]) * 2; q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, s / 4, (m[1, 0] - m[0, 1]) / s]
    q = np.array(q); return q / np.linalg.norm(q)          # x, y, z, w


def rotm(ax, deg):
    ax = np.asarray(ax, float); ax = ax / np.linalg.norm(ax); a = np.radians(deg)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def mir(ax):
    """world rotation axis mirrored from the left side to the right side (x -> -x reflection)"""
    return [ax[0], -ax[1], -ax[2]]


def _aim(M, d):
    y = M[:3, 1]; d = np.asarray(d, float); d = d / np.linalg.norm(d); c = np.cross(y, d); s = np.linalg.norm(c)
    if s > 1e-9: M[:3, :3] = rotm(c, np.degrees(np.arctan2(s, y @ d))) @ M[:3, :3]
    elif y @ d < 0: M[:3, :3] = rotm(M[:3, 0], 180) @ M[:3, :3]


def child_of(i):
    k = [j for j in range(NB) if par[j] == i and BONES[j]['kind'] == 'seg']; return k[0] if k else None


def solve(pose):
    """pose: bone -> spec, applied in this order:
       'keep': True        world rotation = rest world rotation (e.g. feet stay flat)
       'w': [(axis, deg)]  rotations about world axes through the bone head
       'aim': dir          rotate (minimal arc) so the bone points along a world direction
       'ik': (target, pole) two-bone IK on this bone + its child so the grandchild head reaches target (asset space);
                            pole = world direction the middle joint bends towards
       'move': delta       world translation of the bone head (root / pelvis).
    Returns world matrices [NB,4,4] in asset space."""
    pose = {k: dict(v) for k, v in pose.items()}
    Wp = np.zeros((NB, 4, 4))
    for i in range(NB):
        Pm = Wp[par[i]] if par[i] >= 0 else np.eye(4)
        M = Pm @ LOCAL[i]; spec = pose.get(names[i], {})
        if spec.get('keep'): M[:3, :3] = REST[i][:3, :3]
        for ax, dg in spec.get('w', []):
            M[:3, :3] = rotm(ax, dg) @ M[:3, :3]
        if spec.get('wl') and par[i] >= 0:     # axes given in the REST frame, carried by the parent's pose (lids follow a turned/tilted head)
            Rp = Pm[:3, :3] @ REST[par[i]][:3, :3].T
            for ax, dg in spec['wl']: M[:3, :3] = rotm(Rp @ np.asarray(ax, float), dg) @ M[:3, :3]
        if 'aim' in spec: _aim(M, spec['aim'])
        if 'move' in spec: M[:3, 3] += np.asarray(spec['move'], float)
        if 'ik' in spec:
            tgt, pole = np.asarray(spec['ik'][0], float), np.asarray(spec['ik'][1], float)
            c = child_of(i); l1 = np.linalg.norm(T[i] - H[i]); l2 = np.linalg.norm(T[c] - H[c])
            A = M[:3, 3]; D = tgt - A; d = np.clip(np.linalg.norm(D), abs(l1 - l2) + 1e-4, l1 + l2 - 1e-4); u = D / np.linalg.norm(D)
            a = (l1 * l1 - l2 * l2 + d * d) / (2 * d); h = np.sqrt(max(l1 * l1 - a * a, 0))
            pv = pole - (pole @ u) * u; pv = pv / (np.linalg.norm(pv) + 1e-12)
            knee = A + a * u + h * pv
            _aim(M, knee - A)
            cs = pose.setdefault(names[c], {}); cs['aim'] = (A + u * d) - knee
        Wp[i] = M
    return Wp


def local_delta(Wp):
    """per bone: delta rotation quaternion (bone space, relative to rest) and translation delta in parent space"""
    q = np.zeros((NB, 4)); t = np.zeros((NB, 3))
    for i in range(NB):
        Pm = Wp[par[i]] if par[i] >= 0 else np.eye(4)
        Lc = np.linalg.inv(Pm) @ Wp[i]
        q[i] = quat(LOCAL[i][:3, :3].T @ Lc[:3, :3]); t[i] = Lc[:3, 3] - LOCAL[i][:3, 3]
    return q, t


def local_mats(Wp):
    """node TRS for glTF: translation, rotation(quat xyzw) of each joint relative to its parent"""
    out = []
    for i in range(NB):
        Pm = Wp[par[i]] if par[i] >= 0 else np.eye(4)
        Lc = np.linalg.inv(Pm) @ Wp[i]; out.append((Lc[:3, 3].copy(), quat(Lc[:3, :3])))
    return out


def skin_mats(Wp): return np.einsum('bij,bjk->bik', Wp, np.linalg.inv(REST))


def lbs(P, J, W, S, N=None):
    Mb = np.zeros((len(P), 3, 4), np.float32); S32 = S[:, :3, :].astype(np.float32)
    for k in range(4): Mb += W[:, k, None, None].astype(np.float32) * S32[J[:, k].astype(np.int64)]
    q = np.einsum('vij,vj->vi', Mb[:, :, :3], P.astype(np.float32)) + Mb[:, :, 3]
    if N is None: return q
    n = np.einsum('vij,vj->vi', Mb[:, :, :3], N.astype(np.float32)); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    return q, n
