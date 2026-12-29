"""Read a skinned glTF/GLB with numpy only and pose it from its own animation (what a viewer does).
usage as module: G = GlbRig(path); G.pose('blink', 0.18) -> {mesh_name: (P_posed[n,3], N or None)}"""
import sys, json, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mh_common import read, acc


def qmat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class GlbRig:
    def __init__(self, path):
        self.g, self.b = read(path); g = self.g
        self.nodes = g['nodes']; sk = g['skins'][0]; self.joints = sk['joints']
        self.ibm = acc(g, self.b, sk['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1)   # column-major -> matrices
        self.parent = {}
        for i, n in enumerate(self.nodes):
            for c in n.get('children', []): self.parent[c] = i
        self.anims = {a['name']: a for a in g['animations']}
        self.meshes = {}
        for i, n in enumerate(self.nodes):
            if 'mesh' not in n: continue
            pr = g['meshes'][n['mesh']]['primitives'][0]; at = pr['attributes']
            self.meshes[n.get('name', f'mesh{i}')] = dict(
                node=i, P=acc(g, self.b, at['POSITION']).astype(np.float64), J=acc(g, self.b, at['JOINTS_0']).astype(np.int64),
                W=acc(g, self.b, at['WEIGHTS_0']).astype(np.float64), F=acc(g, self.b, pr['indices']).reshape(-1, 3).astype(np.int64),
                tr=np.array(n.get('translation', [0, 0, 0]), float))
        self.jnames = [self.nodes[j]['name'] for j in self.joints]

    def duration(self, clip):
        return max(acc(self.g, self.b, s['input']).max() for s in self.anims[clip]['samplers'])

    def _cacc(self, i):
        c = self.__dict__.setdefault('_cache', {})
        if i not in c: c[i] = acc(self.g, self.b, i)
        return c[i]

    def _sample(self, clip, t):
        g, b = self.g, self.b; a = self.anims[clip]; out = {}
        for ch in a['channels']:
            s = a['samplers'][ch['sampler']]; ts = self._cacc(s['input']).ravel(); vs = self._cacc(s['output'])
            tt = np.clip(t, ts[0], ts[-1]); k = int(np.clip(np.searchsorted(ts, tt, 'right') - 1, 0, len(ts) - 2))
            f = 0.0 if ts[k + 1] == ts[k] else (tt - ts[k]) / (ts[k + 1] - ts[k]); v0, v1 = vs[k].astype(float), vs[k + 1].astype(float)
            if ch['target']['path'] == 'rotation':
                if v0 @ v1 < 0: v1 = -v1
                v = (1 - f) * v0 + f * v1; v /= np.linalg.norm(v)
            else: v = (1 - f) * v0 + f * v1
            out[(ch['target']['node'], ch['target']['path'])] = v
        return out

    def world(self, clip=None, t=0.0):
        S = self._sample(clip, t) if clip else {}; W = {}
        def get(i):
            if i in W: return W[i]
            n = self.nodes[i]; tr = S.get((i, 'translation'), np.array(n.get('translation', [0, 0, 0]), float))
            q = S.get((i, 'rotation'), np.array(n.get('rotation', [0, 0, 0, 1]), float))
            M = np.eye(4); M[:3, :3] = qmat(q)*S.get((i, 'scale'), np.array(n.get('scale', [1, 1, 1]), float)); M[:3, 3] = tr
            W[i] = (get(self.parent[i]) @ M) if i in self.parent else M; return W[i]
        for i in range(len(self.nodes)): get(i)
        return W

    def skin_mats(self, clip=None, t=0.0):
        W = self.world(clip, t); return np.stack([W[j] @ self.ibm[k] for k, j in enumerate(self.joints)])

    def pose(self, clip=None, t=0.0, only=None):
        """returns {mesh: P posed in the scene-root space (the mesh's parent node transform is NOT applied)}"""
        S = self.skin_mats(clip, t); out = {}
        for n, m in self.meshes.items():
            if only and not only(n): continue
            P = m['P'] + (m['tr'] if 'tr' in m and np.any(m['tr']) and 'skin' not in self.nodes[m['node']] else 0)
            Mb = np.zeros((len(P), 4, 4))
            for k in range(4): Mb += m['W'][:, k, None, None] * S[m['J'][:, k]]
            out[n] = np.einsum('vij,vj->vi', Mb[:, :3, :3], P) + Mb[:, :3, 3]
        return out
