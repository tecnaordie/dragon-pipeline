"""Use the relaxed weights only round edges that the old weights overstretch in some pose; everything else keeps its approved weights.
usage: py adult_mixweights.py <old.glb> <relaxed.glb> <out.glb> [limit=2.4] [core=5] [fade=8]     (same mesh, same clips; old = file given to the relax)"""
import os, sys, pathlib
os.environ.setdefault('DRAGONPIPE_SPECIES', 'dragon_j_adult')
import numpy as np
from scipy.sparse import coo_matrix
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]/'dragonpipe'))
from glbskin import GlbRig
from rigposes import Poser, skin
from mh_common import read, write


def main(old, new, dst, limit=2.4, core=5, fade=8):
    A, B = GlbRig(old), GlbRig(new); P_ = Poser(A); g, b = read(new); b = bytearray(b); nj = len(A.jnames); poses = [W@A.ibm for W in P_.poses().values()]+[P_.clip(a['name'], t)@A.ibm for a in A.g['animations'] for t in (0., .18, .4, .8, 1.2)]
    def put(i, arr): a = g['accessors'][i]; off = g['bufferViews'][a['bufferView']].get('byteOffset', 0)+a.get('byteOffset', 0); b[off:off+arr.nbytes] = arr.tobytes()
    for nm, m in A.meshes.items():
        k = B.meshes[nm]; P, F = m['P'], m['F']; assert len(k['P']) == len(P); _, u = np.unique(np.round(P, 6), axis=0, return_inverse=True); u = u.ravel(); n = u.max()+1; E = np.unique(np.sort(np.r_[F[:, :2], F[:, 1:], F[:, [0, 2]]], 1), axis=0); L = np.linalg.norm(P[E[:, 0]]-P[E[:, 1]], axis=1); ok = L > .002; e, L = E[ok], L[ok]; bad = np.zeros(len(e), bool)
        for W in poses: Q = skin(m, W); bad |= np.linalg.norm(Q[e[:, 0]]-Q[e[:, 1]], axis=1) > limit*L
        x = np.zeros(n); x[u[e[bad].ravel()]] = 1; U = u[E]; Ad = coo_matrix((np.ones(2*len(U)), (np.r_[U[:, 0], U[:, 1]], np.r_[U[:, 1], U[:, 0]])), shape=(n, n)).tocsr(); step = np.full(n, 1e9); step[x > 0] = 0
        for i in range(1, int(core+fade)): x = ((x+Ad@x) > 0).astype(float); step[(x > 0) & (step > 1e8)] = i
        t = np.clip((step-core)/fade, 0, 1); mix = (1-t*t*(3-2*t))[u]; D = np.zeros((len(P), nj)); r = np.arange(len(P))[:, None]; np.add.at(D, (r, m['J']), m['W']*(1-mix[:, None])); np.add.at(D, (r, k['J']), k['W']*mix[:, None])
        Q4 = np.argsort(-D, 1)[:, :4]; V = np.take_along_axis(D, Q4, 1); V /= V.sum(1)[:, None]; z = mix == 0; Q4[z], V[z] = m['J'][z], m['W'][z]; at = g['meshes'][g['nodes'][k['node']]['mesh']]['primitives'][0]['attributes']
        put(at['JOINTS_0'], Q4.astype({5121: np.uint8, 5123: np.uint16}[g['accessors'][at['JOINTS_0']]['componentType']])); put(at['WEIGHTS_0'], V.astype(np.float32)); print(nm, 'overstretched edges', int(bad.sum()), 'verts on relaxed weights %.0f %%' % (100*(mix > .5).mean()), flush=True)
    write(dst, g, b)


if __name__ == '__main__': main(*sys.argv[1:4], *map(float, sys.argv[4:]))
