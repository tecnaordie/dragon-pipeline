"""Append the 6 saddle bones (same names, order and frames as adult.py extend()) to a finished game GLB; no vertex, clip or index changes.
usage: py adult_sockets.py <species> <in.glb> <out.glb> [--preview]     placement = "saddle" of species/<species>.json (saddle_fit.py)
--preview also hangs the real saddle on the socket (for looking only, never ship that file)"""
import os, sys, json, pathlib
os.environ.setdefault('DRAGONPIPE_SPECIES', 'dragon_j_adult')
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path.insert(0, str(HERE.parent/'dragonpipe'))
from mh_common import read, write, add_acc, acc
from rigposes import quat
SAD = ROOT/'work/dragon_saddle/final'; REQ = ('saddle_socket', 'seat', 'grip_L', 'grip_R', 'stirrup_L', 'stirrup_R')


def add(sp, src, dst, preview=False):
    sad = json.loads((HERE/'species'/f'{sp}.json').read_text())['saddle']; size = json.loads((SAD/'saddle_sizes.json').read_text())[sad['size_class']]; S = sad['dragon_preview_scale']
    g, b = read(src); b = bytearray(b); sk = g['skins'][0]; nm = [g['nodes'][j]['name'] for j in sk['joints']]; ib = acc(g, b, sk['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1).astype(float)
    p = np.radians(sad['pitch_deg']); R = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]]); y = R @ [0, 0, -1.]; x = np.array([1., 0, 0]); F = np.stack([x, y, np.cross(x, y)], 1); pos = np.array(sad['pos_gltf_m'], float)
    rest = {n: np.linalg.inv(ib[i]) for i, n in enumerate(nm)}; W = {n: np.eye(4) for n in REQ}
    for n in REQ: W[n][:3, :3] = F; W[n][:3, 3] = pos if n == 'saddle_socket' else pos + R @ (np.array(size['marker_positions_m'][n], float)/S)
    if 'saddle_socket' in nm:          # placement update
        ids = {n: sk['joints'][nm.index(n)] for n in REQ}; ib2 = ib.copy()
        for n in REQ: ib2[nm.index(n)] = np.linalg.inv(W[n])
    else:
        ids = {}
        for n in REQ: g['nodes'].append(dict(name=n)); ids[n] = len(g['nodes'])-1; sk['joints'].append(ids[n])
        ib2 = np.concatenate([ib, [np.linalg.inv(W[n]) for n in REQ]]); g['nodes'][ids['saddle_socket']]['children'] = [ids[n] for n in REQ[1:]]; pj = sk['joints'][nm.index(sad['parent_bone'])]; g['nodes'][pj].setdefault('children', []).append(ids['saddle_socket'])
        for a in g['animations']:      # constant keys, as the pipeline writes for every joint
            tin = a['samplers'][0]['input']; k = g['accessors'][tin]['count']
            for n in REQ:
                L = np.linalg.inv(rest[sad['parent_bone']] if n == 'saddle_socket' else W['saddle_socket']) @ W[n]
                a['channels'].append(dict(sampler=len(a['samplers']), target=dict(node=ids[n], path='rotation'))); a['samplers'].append(dict(input=tin, output=add_acc(g, b, np.tile(quat(L[:3, :3]), (k, 1)).astype(np.float32), 5126, 'VEC4', target=None), interpolation='LINEAR'))
    for n in REQ:
        L = np.linalg.inv(rest[sad['parent_bone']] if n == 'saddle_socket' else W['saddle_socket']) @ W[n]; g['nodes'][ids[n]].update(translation=L[:3, 3].tolist(), rotation=quat(L[:3, :3]).tolist())
    sk['inverseBindMatrices'] = add_acc(g, b, ib2.transpose(0, 2, 1).reshape(-1, 16).astype(np.float32), 5126, 'MAT4', target=None)
    if preview:
        h, d = read(SAD/'dragon_saddle_game.glb'); pr = h['meshes'][0]['primitives'][0]; at = pr['attributes']; P = acc(h, d, at['POSITION'])*size['mesh_scale']/S
        g['materials'].append(dict(name='sad', pbrMetallicRoughness=dict(baseColorFactor=[.45, .2, .06, 1])))
        P = P @ R.T + pos; J = np.zeros((len(P), 4), np.uint16); J[:, 0] = sk['joints'].index(ids['saddle_socket']); Wt = np.zeros((len(P), 4), np.float32); Wt[:, 0] = 1
        g['meshes'].append(dict(name='SaddlePreview', primitives=[dict(attributes=dict(POSITION=add_acc(g, b, P.astype(np.float32), 5126, 'VEC3', True), NORMAL=add_acc(g, b, (acc(h, d, at['NORMAL']) @ R.T).astype(np.float32), 5126, 'VEC3'), JOINTS_0=add_acc(g, b, J, 5123, 'VEC4'), WEIGHTS_0=add_acc(g, b, Wt, 5126, 'VEC4')), indices=add_acc(g, b, acc(h, d, pr['indices']).ravel().astype(np.uint32), 5125, 'SCALAR', target=34963), material=len(g['materials'])-1)]))
        g['nodes'].append(dict(name='SaddlePreview', mesh=len(g['meshes'])-1, skin=0)); g['nodes'][g['scenes'][0]['nodes'][0]]['children'].append(len(g['nodes'])-1)
    g['buffers'] = [dict(byteLength=len(b))]; write(dst, g, b); print(sp, 'sockets', sad['pos_gltf_m'], sad['parent_bone'])


if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if x != '--preview']; add(*a, preview='--preview' in sys.argv)

