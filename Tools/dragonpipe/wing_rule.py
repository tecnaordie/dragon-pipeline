"""Rule-based wing isolation (generic: pass bone names / skeleton arrays).
 head-neck-ness of a vertex = its region label is a head/neck/horn/ear_frill/crest bone, OR (for vertices labelled wing/clavicle by the
 geodesic pass, e.g. mane spikes at |x|>0.19) it is closer to a head/neck bone than to any wing bone.
 zero_wing(): wing weights on head-neck vertices become EXACTLY 0 and the rest is renormalised (fallback = the label bone).
 Used by 20_relax_weights.py (projection after every relax step), 22_wing_zero.py (hero) and 16_build_gltf.py (proxy/LOD transfer)."""
import numpy as np

HEAD_PREFIX = ('head', 'jaw', 'neck_', 'horn_', 'ear_frill', 'crest', 'tongue')
WING_PREFIX = ('wing_',)


def segdist(P, a, b):
    ab = b - a; t = np.clip(((P - a) @ ab) / max(float(ab @ ab), 1e-12), 0, 1)
    return np.linalg.norm(P - (a + t[:, None] * ab), axis=1)


def headneck_mask(P, lab, names, H, T):
    """P [n,3] float32, lab [n] bone index of the region label (or nearest-region bone for a transferred mesh)"""
    hid = [i for i, n in enumerate(names) if n.startswith(HEAD_PREFIX)]; wid_ = [i for i, n in enumerate(names) if n.startswith(WING_PREFIX) or n.startswith('clavicle')]
    m = np.isin(lab, hid)
    cand = np.flatnonzero(~m & np.isin(lab, wid_))
    if len(cand):
        dh = np.min([segdist(P[cand], H[i].astype(np.float32), T[i].astype(np.float32)) for i in hid if not names[i].startswith('tongue')], axis=0)
        dw = np.min([segdist(P[cand], H[i].astype(np.float32), T[i].astype(np.float32)) for i in wid_], axis=0)
        m[cand[dh < dw]] = True
    return m


def zero_wing(J, W, mask, names, fallback):
    isw = np.array([n.startswith(WING_PREFIX) for n in names])[J.astype(np.int64)]
    W = W.copy(); J = J.copy(); kill = mask[:, None] & isw; W[kill] = 0
    dead = mask & (W.sum(1) < 1e-3); J[dead, 0] = fallback[dead]; W[dead, 0] = 1
    W /= np.maximum(W.sum(1, keepdims=True), 1e-9); return J, W

