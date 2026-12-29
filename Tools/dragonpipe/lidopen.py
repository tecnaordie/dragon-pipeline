"""Limits how far the upper eyelids open in the roar clip (their dark edge came through the brow): keeps `share` of the turn away from the first idle frame.
usage: py lidopen.py <in.glb> <out.glb> [share=.5] [clip=roar]"""
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'dragonpipe_adult'))
from scipy.spatial.transform import Rotation as R
from mh_common import read, write
o = dict(a.split('=') for a in sys.argv[3:]); g, b = read(sys.argv[1]); b = bytearray(b)
def key(clip, node):
    a = next(x for x in g['animations'] if x['name'] == clip); c = next(c for c in a['channels'] if c['target'] == dict(node=node, path='rotation')); ac = g['accessors'][a['samplers'][c['sampler']]['output']]; assert ac['componentType'] == 5126
    return np.frombuffer(b, np.float32, ac['count']*4, g['bufferViews'][ac['bufferView']].get('byteOffset', 0)+ac.get('byteOffset', 0)).reshape(-1, 4)
for i, n in enumerate(g['nodes']):
    if not n.get('name', '').startswith('eyelid_upper'): continue
    q = key(o.get('clip', 'roar'), i); r = R.from_quat(key('idle', i)[0]); d = (r.inv()*R.from_quat(q)).as_rotvec(); print(n['name'], 'max turn', round(float(np.degrees(np.linalg.norm(d, axis=1).max())), 1)); v = (r*R.from_rotvec(d*float(o.get('share', .5)))).as_quat().astype(np.float32); v[(v*q).sum(1) < 0] *= -1; p = q.tobytes(); k = b.find(p); assert k >= 0 and b.count(p) == 1; del q; b = bytearray(bytes(b[:k])+v.tobytes()+bytes(b[k+len(p):]))
write(sys.argv[2], g, b)
