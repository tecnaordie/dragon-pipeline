"""Shared helpers for the dragon pipeline (pure Python + numpy, no Blender).
Coordinates: glTF Y-up metres, the dragon faces +Z, its left side is +X.
Paths: SRC is read-only. WORK holds big intermediates, OUT holds deliverables."""
import json, struct, os
from pathlib import Path
import numpy as np

from settings import *

def read(path):
    with open(path, 'rb') as f:
        f.read(12); n, _ = struct.unpack('<II', f.read(8)); g = json.loads(f.read(n))
        m, _ = struct.unpack('<II', f.read(8)); b = f.read(m)
    return g, b


def acc(g, b, i):
    a = g['accessors'][i]; v = g['bufferViews'][a['bufferView']]
    k = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}[a['type']]
    dt = {5126: '<f4', 5125: '<u4', 5123: '<u2', 5121: 'u1'}[a['componentType']]
    stride = v.get('byteStride')
    off = v.get('byteOffset', 0) + a.get('byteOffset', 0)
    if stride and stride != k * np.dtype(dt).itemsize:
        raw = np.frombuffer(b, np.uint8, count=stride * a['count'], offset=off).reshape(-1, stride)
        return raw[:, :k * np.dtype(dt).itemsize].copy().view(dt).reshape(-1, k)
    return np.frombuffer(b, dtype=dt, count=a['count'] * k, offset=off).reshape(-1, k)


def write(path, g, b):
    g['buffers'][0]['byteLength'] = len(b)
    j = json.dumps(g, separators=(',', ':')).encode(); j += b' ' * ((-len(j)) % 4)
    b = bytes(b) + b'\0' * ((-len(b)) % 4); g['buffers'][0]['byteLength'] = len(b)
    j = json.dumps(g, separators=(',', ':')).encode(); j += b' ' * ((-len(j)) % 4)
    with open(path, 'wb') as f:
        f.write(struct.pack('<4sII', b'glTF', 2, 28 + len(j) + len(b)))
        f.write(struct.pack('<I4s', len(j), b'JSON')); f.write(j)
        f.write(struct.pack('<I4s', len(b), b'BIN\0')); f.write(b)


def add_view(g, data, arr, target=None):
    data.extend(b'\0' * ((-len(data)) % 4)); off = len(data); raw = np.ascontiguousarray(arr).tobytes(); data.extend(raw)
    v = {'buffer': 0, 'byteOffset': off, 'byteLength': len(raw)}
    if target: v['target'] = target
    g['bufferViews'].append(v); return len(g['bufferViews']) - 1


def add_acc(g, data, arr, ctype, typ, minmax=False, target=34962):
    a = {'bufferView': add_view(g, data, arr, target), 'componentType': ctype, 'count': len(arr), 'type': typ}
    if minmax: a['min'] = np.asarray(arr).min(0).tolist(); a['max'] = np.asarray(arr).max(0).tolist()
    g['accessors'].append(a); return len(g['accessors']) - 1


def source():
    """hero body: gltf, bin, positions, normals, uv, faces"""
    g, b = read(SRC); pr = g['meshes'][0]['primitives'][0]
    p = acc(g, b, pr['attributes']['POSITION']); n = acc(g, b, pr['attributes']['NORMAL'])
    uv = acc(g, b, pr['attributes']['TEXCOORD_0']); f = acc(g, b, pr['indices']).reshape(-1, 3)
    return g, b, p, n, uv, f


def fit_sphere(Q, iters=6):
    """robust least-squares sphere through points Q: returns centre, radius, rms of inliers"""
    keep = np.ones(len(Q), bool)
    for _ in range(iters):
        q = Q[keep]; sol = np.linalg.lstsq(np.c_[2 * q, np.ones(len(q))], (q ** 2).sum(1), rcond=None)[0]
        c = sol[:3]; r = float(np.sqrt(sol[3] + c @ c)); res = np.abs(np.linalg.norm(Q - c, axis=1) - r)
        keep = res < max(0.004, np.percentile(res, 60))
    return c, r, float(res[keep].std())


def smooth01(t):
    t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)


def jdump(obj, path):
    Path(path).write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)), encoding='utf-8')
