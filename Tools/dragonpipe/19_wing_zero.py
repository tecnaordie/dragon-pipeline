"""Wing isolation rule (from the Moon fix, see wing_rule.py): wing_* weights on head/neck/mane/horn/frill/crest vertices become exactly 0.
Run right after 12_weights.py. It rewrites WORK/weights.npz and refreshes WORK/weights_orig.npz (the start point of 20_relax_weights.py).
usage: py 19_wing_zero.py"""
import numpy as np, shutil
from rig_core import *
from wing_rule import *
WZ = dict(np.load(WORK / 'weights.npz')); kJ, kW = f'{NAME}_Body__J', f'{NAME}_Body__W'
g, b = read(WORK / 'hero_face.glb'); nd = [n for n in g['nodes'] if n.get('name') == f'{NAME}_Body'][0]
P = acc(g, b, g['meshes'][nd['mesh']]['primitives'][0]['attributes']['POSITION']).astype(np.float32) + np.array(nd.get('translation', [0, 0, 0]), np.float32)
lab = np.load(WORK / 'labels.npy').astype(np.int64); J, W = WZ[kJ].astype(np.int64), WZ[kW]
isw = np.array([n.startswith('wing_') for n in names])
m = headneck_mask(P, lab, names, H, T); before = float((W * isw[J]).sum(1)[m].max())
J2, W2 = zero_wing(J, W, m, names, lab)
WZ[kJ], WZ[kW] = J2.astype(np.uint16), W2.astype(np.float32)
print('head/neck/mane verts', int(m.sum()), 'max wing weight on them: before', round(before, 3), 'after', float((W2 * isw[J2]).sum(1)[m].max()))
np.savez(WORK / 'weights.npz', **WZ); shutil.copy(WORK / 'weights.npz', WORK / 'weights_orig.npz')
