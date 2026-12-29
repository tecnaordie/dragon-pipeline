"""Pure numpy glTF/GLB reader and writer for dragonforge.

Rules: the BIN chunk is memory-mapped (3.5 M triangle GLBs
are ~170 MB), accessors come back as float32/uint32 numpy arrays without Python loops, and writing never
re-encodes image bytes: compact() copies every referenced bufferView verbatim.
"""
import json, struct
import numpy as np

CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT2': 4, 'MAT3': 9, 'MAT4': 16}
CT_OF = {np.dtype(v): k for k, v in CT.items()}

def read_glb(path):
    """-> (json dict, uint8 memmap of the BIN chunk). Mesh data is read lazily through accessor()."""
    with open(path, 'rb') as f:
        magic, ver, _ = struct.unpack('<4sII', f.read(12))
        assert magic == b'glTF' and ver == 2, 'not a GLB 2.0 file'
        n, kind = struct.unpack('<II', f.read(8)); assert kind == 0x4E4F534A
        J = json.loads(f.read(n))
        off = 20 + n
        f.seek(off); hdr = f.read(8)
        if len(hdr) < 8:
            return J, np.zeros(0, np.uint8)
        bl, kind = struct.unpack('<II', hdr); assert kind == 0x004E4942
    return J, np.memmap(path, np.uint8, 'r', offset=off + 8, shape=(bl,))

def accessor(J, buf, i):
    """Accessor i as ndarray (count, ncomp) or (count,) for SCALAR. Handles byteStride; ignores sparse."""
    a = J['accessors'][i]; v = J['bufferViews'][a['bufferView']] if 'bufferView' in a else None
    dt = np.dtype(CT[a['componentType']]); n = NC[a['type']]; cnt = a['count']
    if v is None:
        return np.zeros((cnt, n) if n > 1 else cnt, dt)
    o = v.get('byteOffset', 0) + a.get('byteOffset', 0); stride = v.get('byteStride', 0); es = n * dt.itemsize
    if stride and stride != es:
        raw = np.asarray(buf[o:o + stride * (cnt - 1) + es])
        raw = np.lib.stride_tricks.as_strided(raw, (cnt, es), (stride, 1))
        x = np.ascontiguousarray(raw).view(dt)
    else:
        x = np.asarray(buf[o:o + cnt * es]).view(dt)
    return x.reshape(cnt, n) if n > 1 else x.reshape(cnt)

def node_world(J):
    """world 4x4 per node index (column vectors)."""
    W = {}
    def mat(nd):
        if 'matrix' in nd:
            return np.array(nd['matrix'], float).reshape(4, 4).T
        M = np.eye(4)
        if 'scale' in nd: M = np.diag(list(nd['scale']) + [1]) @ M
        if 'rotation' in nd:
            x, y, z, w = nd['rotation']
            R = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                          [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                          [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
            R4 = np.eye(4); R4[:3, :3] = R; M = R4 @ M
        if 'translation' in nd:
            T = np.eye(4); T[:3, 3] = nd['translation']; M = T @ M
        return M
    def walk(i, P):
        M = P @ mat(J['nodes'][i]); W[i] = M
        for c in J['nodes'][i].get('children', []): walk(c, M)
    scene = J['scenes'][J.get('scene', 0)] if J.get('scenes') else {'nodes': list(range(len(J.get('nodes', []))))}
    for r in scene['nodes']: walk(r, np.eye(4))
    return W

def mesh_arrays(J, buf, world=True):
    """Concatenate every triangle primitive of every mesh node.
    -> dict(P float32 (V,3), UV float32 (V,2)|None, F uint32 (T,3), prims=[(node, mesh, prim, v0, v1, t0, t1, material)])"""
    W = node_world(J) if world else {}
    Ps, UVs, Fs, info = [], [], [], []; v0 = t0 = 0
    for ni, nd in enumerate(J.get('nodes', [])):
        if 'mesh' not in nd: continue
        M = W.get(ni, np.eye(4))
        for pi, pr in enumerate(J['meshes'][nd['mesh']]['primitives']):
            if pr.get('mode', 4) != 4: continue
            P = accessor(J, buf, pr['attributes']['POSITION']).astype(np.float32)
            if not np.allclose(M, np.eye(4)):
                P = (P @ M[:3, :3].T.astype(np.float32) + M[:3, 3].astype(np.float32)).astype(np.float32)
            F = (accessor(J, buf, pr['indices']).astype(np.uint32).reshape(-1, 3) if 'indices' in pr
                 else np.arange(len(P), dtype=np.uint32).reshape(-1, 3))
            UV = accessor(J, buf, pr['attributes']['TEXCOORD_0']).astype(np.float32) if 'TEXCOORD_0' in pr['attributes'] else None
            Ps.append(P); Fs.append(F + np.uint32(v0)); UVs.append(UV)
            info.append((ni, nd['mesh'], pi, v0, v0 + len(P), t0, t0 + len(F), pr.get('material')))
            v0 += len(P); t0 += len(F)
    uv = None if any(u is None for u in UVs) or not UVs else np.concatenate(UVs)
    return dict(P=np.concatenate(Ps), UV=uv, F=np.concatenate(Fs), prims=info)

def load_mutable(path):
    """-> (J, bytearray bin) for editing."""
    J, buf = read_glb(path)
    return J, bytearray(buf)

def add_view(J, data, arr, target=None):
    """Append arr to the BIN bytearray, register a bufferView; returns its index."""
    data.extend(b'\0' * ((-len(data)) % 4)); off = len(data)
    raw = np.ascontiguousarray(arr).tobytes(); data.extend(raw)
    v = {'buffer': 0, 'byteOffset': off, 'byteLength': len(raw)}
    if target: v['target'] = target
    J['bufferViews'].append(v); return len(J['bufferViews']) - 1

def add_acc(J, data, arr, typ=None, minmax=False, target=None):
    """Append an accessor for arr (dtype decides componentType; typ inferred from shape)."""
    arr = np.ascontiguousarray(arr)
    typ = typ or {1: 'SCALAR', 2: 'VEC2', 3: 'VEC3', 4: 'VEC4'}[1 if arr.ndim == 1 else arr.shape[1]]
    a = {'bufferView': add_view(J, data, arr, target), 'componentType': CT_OF[arr.dtype], 'count': len(arr), 'type': typ}
    if minmax: a['min'] = arr.min(0).tolist() if arr.ndim > 1 else [arr.min().item()]; a['max'] = arr.max(0).tolist() if arr.ndim > 1 else [arr.max().item()]
    J.setdefault('accessors', []).append(a); return len(J['accessors']) - 1

def replace_geometry(J, data, node, prim=0, P=None, UV=None, N=None, F=None):
    """Point a primitive at new arrays (appended); old views become orphans, removed by compact()/write_glb."""
    pr = J['meshes'][J['nodes'][node]['mesh']]['primitives'][prim]
    if P is not None: pr['attributes']['POSITION'] = add_acc(J, data, P.astype(np.float32), 'VEC3', True, 34962)
    if N is not None: pr['attributes']['NORMAL'] = add_acc(J, data, N.astype(np.float32), 'VEC3', False, 34962)
    if UV is not None: pr['attributes']['TEXCOORD_0'] = add_acc(J, data, UV.astype(np.float32), 'VEC2', False, 34962)
    if F is not None: pr['indices'] = add_acc(J, data, np.asarray(F, np.uint32).ravel(), 'SCALAR', False, 34963)

def compact(J, data):
    """Rebuild the BIN keeping only referenced bufferViews, bytes copied verbatim (images stay byte-identical).
    -> (new J, new bytearray)."""
    import copy
    J = copy.deepcopy(J); used = set()
    for a in J.get('accessors', []):
        if 'bufferView' in a: used.add(a['bufferView'])
        sp = a.get('sparse')
        if sp: used |= {sp['indices']['bufferView'], sp['values']['bufferView']}
    for im in J.get('images', []):
        if 'bufferView' in im: used.add(im['bufferView'])
    out = bytearray(); remap = {}; views = []
    for i in sorted(used):
        v = dict(J['bufferViews'][i]); out.extend(b'\0' * ((-len(out)) % 4))
        o = v.get('byteOffset', 0); out.extend(memoryview(data)[o:o + v['byteLength']])
        v['byteOffset'] = len(out) - v['byteLength']; v['buffer'] = 0; remap[i] = len(views); views.append(v)
    J['bufferViews'] = views
    for a in J.get('accessors', []):
        if 'bufferView' in a: a['bufferView'] = remap[a['bufferView']]
        sp = a.get('sparse')
        if sp: sp['indices']['bufferView'] = remap[sp['indices']['bufferView']]; sp['values']['bufferView'] = remap[sp['values']['bufferView']]
    for im in J.get('images', []):
        if 'bufferView' in im: im['bufferView'] = remap[im['bufferView']]
    J['buffers'] = [{'byteLength': len(out)}]
    return J, out

def write_glb(path, J, data, do_compact=True):
    if do_compact: J, data = compact(J, data)
    else: J = dict(J); J['buffers'] = [{'byteLength': len(data)}]
    js = json.dumps(J, separators=(',', ':')).encode(); js += b' ' * ((-len(js)) % 4)
    pad = (-len(data)) % 4; total = 12 + 8 + len(js) + 8 + len(data) + pad
    with open(path, 'wb') as f:
        f.write(struct.pack('<4sII', b'glTF', 2, total))
        f.write(struct.pack('<II', len(js), 0x4E4F534A)); f.write(js)
        f.write(struct.pack('<II', len(data) + pad, 0x004E4942)); f.write(memoryview(data)); f.write(b'\0' * pad)

def image_bytes(J, data):
    """list of raw bytes per embedded image (for byte-identity checks)."""
    out = []
    for im in J.get('images', []):
        v = J['bufferViews'][im['bufferView']]; o = v.get('byteOffset', 0)
        out.append(bytes(memoryview(data)[o:o + v['byteLength']]))
    return out
