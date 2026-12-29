"""Use the original sculpt's geometry buffers on the hero and keep the articulated face parts."""
import copy
import numpy as np

from pipeline import acc, base, idx, out, read, species, write


def vertex_keys(points):
    return np.ascontiguousarray(points).view(np.dtype((np.void,12))).ravel()


def raw_body():
    path = out / f'{species}_hero_rigged.glb'
    source, raw = read(base.SRC)
    g, body = read(path)
    if len(source['meshes']) != 1 or len(source['meshes'][0]['primitives']) != 1:
        raise ValueError('The source-body adapter requires a single original body primitive')
    src = source['meshes'][0]['primitives'][0]
    dst = g['meshes'][0]['primitives'][0]
    ori = acc(source,raw,src['attributes']['POSITION'])
    cut = acc(g,body,dst['attributes']['POSITION'])
    original_keys = vertex_keys(ori)
    keys, first = np.unique(vertex_keys(cut), return_index=True)
    order = np.minimum(np.searchsorted(keys, original_keys), len(keys)-1)
    matched = keys[order] == original_keys
    # A source vertex absent from the face-cut precursor must lie inside a
    # documented eye cut. Every other source vertex inherits its welded bind.
    removed = np.concatenate([np.load(base.WORK / f'face_removed_eye_{s}.npy') for s in 'LR'])
    if not np.isin(original_keys[~matched],vertex_keys(removed.astype('f'))).all():
        raise ValueError('Unmapped original vertices outside the calibrated eye cuts')
    replacements = {}
    for field, src_i in {**src['attributes'], 'indices':src['indices']}.items():
        dst_i = dst['indices'] if field=='indices' else dst['attributes'][field]
        view_i = g['accessors'][dst_i]['bufferView']
        accessor = copy.deepcopy(source['accessors'][src_i])
        src_view = source['bufferViews'][accessor['bufferView']]
        start = src_view.get('byteOffset',0)
        replacements[view_i] = memoryview(raw)[start:start+src_view['byteLength']]
        g['bufferViews'][view_i] = src_view.copy()
        accessor['bufferView'] = view_i
        g['accessors'][dst_i] = accessor
    for field in ('JOINTS_0','WEIGHTS_0'):
        ai = dst['attributes'][field]
        weights = acc(g,body,ai)[first[order]].copy()
        weights[~matched] = [idx['head'],0,0,0] if field=='JOINTS_0' else [1,0,0,0]
        replacements[g['accessors'][ai]['bufferView']] = memoryview(weights).cast('B')
        g['accessors'][ai]['count'] = len(ori)
    rebuilt = bytearray()
    for i,v in enumerate(g['bufferViews']):
        start = v.get('byteOffset',0)
        data = replacements.get(i, memoryview(body)[start:start+v['byteLength']])
        rebuilt.extend(bytes(-len(rebuilt)%4))
        v.update(byteOffset=len(rebuilt), byteLength=len(data))
        rebuilt.extend(data)
    write(path,g,rebuilt)
    print('Original hero body restored.',len(ori),'vertices;',int((~matched).sum()),'eye vertices on head.',flush=True)
