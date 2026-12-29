"""(species-agnostic copy of the moonfix tool) Edge stretch of a skinned GLB under each of its clips (numpy only).
For each clip, >=12 frames (all frames when the clip is shorter): skin the mesh with the clip's own TRS channels (what a viewer does),
ratio = posed edge length / rest edge length.  Reports per clip: % edges >2x, >3x, max ratio, worst dominant-bone pairs.
usage: py clip_stretch.py <glb> [--mesh <Name>_Proxy|<Name>_Body] [--edges 300000] [--frames 16] [--json out.json] [--clips a,b]
Hero: the body mesh has 3.5 M tris, so a random subset of edges is measured (--edges)."""
import sys, json, argparse, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from glbskin import GlbRig

ap = argparse.ArgumentParser(); ap.add_argument('glb'); ap.add_argument('--mesh'); ap.add_argument('--edges', type=int, default=0)
ap.add_argument('--frames', type=int, default=16); ap.add_argument('--json'); ap.add_argument('--clips'); ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()
G = GlbRig(a.glb)
mname = a.mesh or next((k for k in G.meshes if k.endswith('_Proxy')), None) or next(k for k in G.meshes if k.endswith('_Body'))
m = G.meshes[mname]; P0 = m['P']; F = m['F']
E = np.unique(np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1), axis=0)
if a.edges and len(E) > a.edges: E = E[np.random.default_rng(a.seed).choice(len(E), a.edges, replace=False)]
L0 = np.linalg.norm(P0[E[:, 0]] - P0[E[:, 1]], axis=1); ok = L0 > 1e-5; E, L0 = E[ok], L0[ok]
used, inv = np.unique(E.ravel(), return_inverse=True); Ei = inv.reshape(-1, 2)           # local vertex ids of the subset
Pu, Ju, Wu = P0[used], m['J'][used], m['W'][used]; dom = Ju[np.arange(len(Ju)), Wu.argmax(1)]
names = G.jnames; clips = a.clips.split(',') if a.clips else list(G.anims)
print(f'{Path(a.glb).name} mesh {mname}: {len(E)} edges, {len(used)} verts', flush=True)
res = {}
for c in clips:
    tmax = float(max(G._cacc(s['input']).max() for s in G.anims[c]['samplers']))
    nf = int(round(tmax * 30)) + 1; loop = c not in ('roar', 'takeoff', 'land', 'eat_headshake', 'blink')
    fr = np.unique(np.linspace(0, nf - 1 - (1 if loop else 0), min(max(a.frames, 12), nf)).round().astype(int))
    worst = np.zeros(len(E)); cnt2 = cnt3 = tot = 0; mx = 0; pair = {}
    for f in fr:
        S = G.skin_mats(c, f / 30.0); Mb = np.zeros((len(Pu), 4, 4))
        for k in range(4): Mb += Wu[:, k, None, None] * S[Ju[:, k]]
        Q = np.einsum('vij,vj->vi', Mb[:, :3, :3], Pu) + Mb[:, :3, 3]
        r = np.linalg.norm(Q[Ei[:, 0]] - Q[Ei[:, 1]], axis=1) / L0
        worst = np.maximum(worst, r); cnt2 += (r > 2).sum(); cnt3 += (r > 3).sum(); tot += len(r); mx = max(mx, float(r.max()))
        for i in np.flatnonzero(r > 2):
            p = tuple(sorted((names[dom[Ei[i, 0]]], names[dom[Ei[i, 1]]]))); pair[p] = pair.get(p, 0) + 1
    top = sorted(pair.items(), key=lambda kv: -kv[1])[:6]
    res[c] = dict(frames=len(fr), pct_gt2=100 * cnt2 / tot, pct_gt3=100 * cnt3 / tot, max_ratio=mx, edges_ever_gt3=int((worst > 3).sum()),
                  worst_pairs=[['/'.join(k), v] for k, v in top])
    print(f'{c:15s} f={len(fr):3d} >2x {res[c]["pct_gt2"]:6.3f}%  >3x {res[c]["pct_gt3"]:6.3f}%  max {mx:7.2f}  ' + ', '.join(f'{"/".join(k)}:{v}' for k, v in top[:4]), flush=True)
if a.json: json.dump(res, open(a.json, 'w'), indent=1)

