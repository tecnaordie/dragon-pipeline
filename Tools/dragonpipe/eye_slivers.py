"""Remove needle triangles of skin left across the eyeball by the eye cut. usage: py eye_slivers.py <game.glb>  (in place)"""
import sys, pathlib, numpy as np
sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]/'dragonpipe_adult'))
from glbskin import GlbRig
from mh_common import write, acc
from mouth import replace

p = sys.argv[1]; G = GlbRig(p); g = G.g; swap = {}; proxy = next(m for k, m in G.meshes.items() if k.endswith('_Proxy'))
for i, me in enumerate(g['meshes']):
    m = G.meshes[next(n['name'] for n in g['nodes'] if n.get('mesh') == i)]; P, F = m['P'], m['F']; dom = m['J'][np.arange(len(P)), m['W'].argmax(1)]; bad = np.zeros(len(F), bool)
    A, B, C = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]; L = np.stack([np.linalg.norm(A-B, axis=1), np.linalg.norm(B-C, axis=1), np.linalg.norm(C-A, axis=1)]).max(0)
    h = np.linalg.norm(np.cross(B-A, C-A), axis=1)/np.maximum(L, 1e-9); skin = ~np.isin(dom[F], [k for k, n in enumerate(G.jnames) if n.startswith('eye')]).any(1)
    for s in 'LR':
        e = G.jnames.index('eye_'+s); c = np.linalg.inv(G.ibm[e])[:3, 3]; pd = proxy['J'][np.arange(len(proxy['P'])), proxy['W'].argmax(1)] == e
        r = np.linalg.norm(proxy['P'][pd]-c, axis=1).max(); bad |= skin & (np.linalg.norm((A+B+C)/3-c, axis=1) < 1.6*r) & (L > .8*r) & (h < .08*L)
    print(me['name'], 'removed', int(bad.sum()), [(round(float(x), 4), round(float(y), 5)) for x, y in zip(L[bad], h[bad])][:8])
    k = me['primitives'][0]['indices']; swap[k] = F[~bad].reshape(-1).astype(acc(g, G.b, k).dtype)
write(p, g, replace(g, G.b, swap))
