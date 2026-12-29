"""Blender worker: count intersecting triangle pairs between body parts for a batch of posed vertex sets.
usage: blender -b --factory-startup --python bl_pairs.py -- in.npz out.npy"""
import sys, numpy as np
from mathutils.bvhtree import BVHTree
src, dst = sys.argv[sys.argv.index('--')+1:]
d = np.load(src)
F = d['f']; faces = F.tolist(); group = d['g'][F[:, 0]]; n = int(d['g'].max())+1
result = []
for V in d['v']:
    tree = BVHTree.FromPolygons(V.tolist(), faces, all_triangles=True)
    pairs = np.array(tree.overlap(tree), np.int64).reshape(-1, 2)
    pairs = pairs[pairs[:, 0] < pairs[:, 1]]
    A, B = F[pairs[:, 0]], F[pairs[:, 1]]
    pairs = pairs[~(A[:, :, None] == B[:, None, :]).any((1, 2))]
    a, b = group[pairs[:, 0]], group[pairs[:, 1]]
    result.append(np.bincount(np.minimum(a, b)*n + np.maximum(a, b), minlength=n*n))
np.save(dst, np.array(result))
