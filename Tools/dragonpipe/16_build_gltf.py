"""Assemble the deliverable glTFs (numpy only):
  final/dragon_j_hatchling_hero_rigged.glb  hero meshes (geometry/texture bytes untouched) + skin + 12 clips
  final/dragon_j_hatchling_game.glb         proxy + LOD1..3 (one material, baked 4096 maps) + the same skin + 12 clips
Weights on proxy/LODs: per vertex, the hero vertex of the same part among the 8 nearest with the best normal match.
The scene root node f'{NAME}' carries the offset that puts the root bone (under the feet) at the origin."""
import sys, json, numpy as np
from rig_core import *
from scipy.spatial import cKDTree

WZ = np.load(WORK / 'weights.npz'); CL = np.load(WORK / 'clips.npz'); LOD = WORK / 'lod'
CLIPS = ['idle', 'walk', 'run', 'sleep', 'roar', 'wing_flap_loop', 'takeoff', 'glide', 'land', 'eat_headshake', 'tail_wag', 'blink']
FPS = 30


def add_skeleton(g, data, skin_name):
    nodes = g.setdefault('nodes', []); base = len(nodes)
    for i in range(NB):
        M = LOCAL[i]; n = {'name': names[i], 'translation': M[:3, 3].tolist(), 'rotation': quat(M[:3, :3]).tolist()}
        kids = [base + k for k in range(NB) if par[k] == i]
        if kids: n['children'] = kids
        nodes.append(n)
    ibm = np.array([np.linalg.inv(REST[i]).T.ravel() for i in range(NB)], np.float32)
    g['skins'] = [{'name': skin_name, 'joints': list(range(base, base + NB)), 'skeleton': base + NI['root'],
                   'inverseBindMatrices': add_acc(g, data, ibm, 5126, 'MAT4', target=None)}]
    return base


def add_clips(g, data, base):
    g['animations'] = []
    for c in CLIPS:
        Tt, Rr = CL[c + '__t'], CL[c + '__r']; nf = len(Tt)
        tm = add_acc(g, data, (np.arange(nf, dtype=np.float32) / FPS)[:, None], 5126, 'SCALAR', True, target=None)
        ch, sm = [], []
        for i in range(NB):
            sm.append({'input': tm, 'output': add_acc(g, data, Rr[:, i].astype(np.float32), 5126, 'VEC4', target=None), 'interpolation': 'LINEAR'})
            ch.append({'sampler': len(sm) - 1, 'target': {'node': base + i, 'path': 'rotation'}})
            if np.ptp(Tt[:, i], axis=0).max() > 1e-6:
                sm.append({'input': tm, 'output': add_acc(g, data, Tt[:, i].astype(np.float32), 5126, 'VEC3', target=None), 'interpolation': 'LINEAR'})
                ch.append({'sampler': len(sm) - 1, 'target': {'node': base + i, 'path': 'translation'}})
        g['animations'].append({'name': c, 'channels': ch, 'samplers': sm})


def finish(g, data, base, mesh_nodes, name, path):
    g['nodes'].append({'name': name, 'translation': OFFSET.tolist(), 'children': [base + NI['root']] + mesh_nodes})
    g['scenes'] = [{'name': 'Scene', 'nodes': [len(g['nodes']) - 1]}]; g['scene'] = 0
    g['buffers'] = [{'byteLength': len(data)}]; write(path, g, data); print('wrote', path, round(len(data) / 2 ** 20, 1), 'MB')


def hero():
    g, b = read(WORK / 'hero_face.glb'); data = bytearray(b)
    mesh_nodes = [i for i, n in enumerate(g['nodes']) if 'mesh' in n]
    g['nodes'] = [g['nodes'][i] for i in mesh_nodes]
    mesh_nodes = list(range(len(g['nodes'])))
    base = add_skeleton(g, data, f'{NAME}_Skin')
    for mi in mesh_nodes:
        n = g['nodes'][mi]; pr = g['meshes'][n['mesh']]['primitives'][0]
        if 'translation' in n:    # skinned meshes ignore node transforms: bake the part's offset into its vertices
            P = acc(g, data, pr['attributes']['POSITION']) + np.array(n.pop('translation'), np.float32)
            pr['attributes']['POSITION'] = add_acc(g, data, P.astype(np.float32), 5126, 'VEC3', True)
        J, W = WZ[n['name'] + '__J'], WZ[n['name'] + '__W']
        pr['attributes']['JOINTS_0'] = add_acc(g, data, J.astype(np.uint16), 5123, 'VEC4')
        pr['attributes']['WEIGHTS_0'] = add_acc(g, data, W.astype(np.float32), 5126, 'VEC4')
        n['skin'] = 0
    add_clips(g, data, base)
    finish(g, data, base, mesh_nodes, f'{NAME}', OUT / f'{SPECIES}_hero_rigged.glb')


def transfer(P, N, part, src):
    """src: list per part id of (positions, normals, J, W)"""
    J = np.zeros((len(P), 4), np.uint16); W = np.zeros((len(P), 4), np.float32)
    for pid in np.unique(part):
        m = part == pid; sp_, sn, sj, sw = src[pid]; k = min(8, len(sp_))
        d, idx = cKDTree(sp_).query(P[m], k); idx = idx.reshape(len(idx), -1)
        dots = np.einsum('vkj,vj->vk', sn[idx], N[m]); score = dots - 20 * (d.reshape(len(d), -1) - d.reshape(len(d), -1)[:, :1])
        best = idx[np.arange(len(idx)), score.argmax(1)]; J[m] = sj[best]; W[m] = sw[best]
    return J, W


def game():
    PART = json.load(open(LOD / 'part_ids.json')); INV = {v: k for k, v in PART.items()}
    gh, bh = read(WORK / 'hero_face.glb'); src = {}
    for n in gh['nodes']:
        if 'mesh' not in n: continue
        pr = gh['meshes'][n['mesh']]['primitives'][0]
        P = acc(gh, bh, pr['attributes']['POSITION']).astype(np.float64) + np.array(n.get('translation', [0, 0, 0]))
        src[PART[n['name']]] = (P, acc(gh, bh, pr['attributes']['NORMAL']).astype(np.float64), WZ[n['name'] + '__J'], WZ[n['name'] + '__W'])
    g = {'asset': {'version': '2.0', 'generator': f'{SPECIES}_pipeline'}, 'nodes': [], 'meshes': [], 'accessors': [], 'bufferViews': [],
         'materials': [], 'textures': [], 'images': [], 'samplers': [{'magFilter': 9729, 'minFilter': 9987}]}
    data = bytearray()
    def img(fn):
        fx = LOD / fn.replace('.png', '_fixed.png')       # lid-patched basecolor if present (18_fix_lid_texture.py)
        raw = (fx if fx.exists() else LOD / fn).read_bytes(); g['images'].append({'name': fn[:-4], 'mimeType': 'image/png', 'bufferView': add_view(g, data, np.frombuffer(raw, np.uint8))})
        g['textures'].append({'sampler': 0, 'source': len(g['images']) - 1}); return len(g['textures']) - 1
    g['materials'].append({'name': f'M_{NAME}', 'pbrMetallicRoughness': {'baseColorTexture': {'index': img(f'{SPECIES}_basecolor.png')},
                           'metallicRoughnessTexture': {'index': img(f'{SPECIES}_orm.png')}, 'metallicFactor': 1.0, 'roughnessFactor': 1.0},
                           'normalTexture': {'index': img(f'{SPECIES}_normal.png')}, 'occlusionTexture': {'index': 1}})
    from wing_rule import headneck_mask, zero_wing
    HLAB = np.load(WORK / 'labels.npy').astype(np.int64); nb_ = [n for n in gh['nodes'] if n.get('name') == f'{NAME}_Body'][0]
    HP_ = acc(gh, bh, gh['meshes'][nb_['mesh']]['primitives'][0]['attributes']['POSITION']).astype(np.float32)
    base = add_skeleton(g, data, f'{NAME}_Skin'); mesh_nodes = []; rep = {}
    for k, nm in (('proxy', f'{NAME}_Proxy'), ('lod1', f'{NAME}_LOD1'), ('lod2', f'{NAME}_LOD2'), ('lod3', f'{NAME}_LOD3')):
        gl, bl = read(LOD / f'mesh_{k}.glb'); pr = gl['meshes'][0]['primitives'][0]; at = pr['attributes']
        P = acc(gl, bl, at['POSITION']).astype(np.float64) - OFFSET      # the hero root node's OFFSET was baked into the Blender copy; the game root node adds it again
        N = acc(gl, bl, at['NORMAL']).astype(np.float64); UV = acc(gl, bl, at['TEXCOORD_0'])
        part = np.rint(acc(gl, bl, at['_PART']).ravel()).astype(int); F = acc(gl, bl, pr['indices']).ravel().astype(np.uint32)
        J, W = transfer(P, N, part, src)
        rp = WORK / f'game_relaxed_{k}.npz'          # 22_relax_game.py output, used only when it matches this mesh
        if rp.exists():
            r_ = np.load(rp)
            if r_['P'].shape == P.shape and np.allclose(r_['P'], P): J, W = r_['J'].astype(np.uint16), r_['W'].astype(np.float32)
        bm = part == PART[f'{NAME}_Body']; lab_ = HLAB[cKDTree(HP_).query(P[bm])[1]]; hm = headneck_mask(P[bm].astype(np.float32), lab_, names, H, T)      # wing rule on the body part (nearest hero vertex label)
        Jb, Wb = zero_wing(J[bm].astype(np.int64), W[bm], hm, names, lab_); J[bm], W[bm] = Jb.astype(np.uint16), Wb
        a = {'POSITION': add_acc(g, data, P.astype(np.float32), 5126, 'VEC3', True), 'NORMAL': add_acc(g, data, N.astype(np.float32), 5126, 'VEC3'),
             'TEXCOORD_0': add_acc(g, data, UV.astype(np.float32), 5126, 'VEC2'), 'JOINTS_0': add_acc(g, data, J, 5123, 'VEC4'),
             'WEIGHTS_0': add_acc(g, data, W, 5126, 'VEC4')}
        g['meshes'].append({'name': nm, 'primitives': [{'attributes': a, 'indices': add_acc(g, data, F, 5125, 'SCALAR', target=34963), 'material': 0}]})
        g['nodes'].append({'name': nm, 'mesh': len(g['meshes']) - 1, 'skin': 0}); mesh_nodes.append(len(g['nodes']) - 1)
        rep[k] = dict(tris=int(len(F) // 3), verts=int(len(P)), max_influences=int((W > 0).sum(1).max()), weight_sum_min=float(W.sum(1).min()))
        np.savez(WORK / f'game_{k}.npz', P=P, N=N, J=J, W=W, F=F.reshape(-1, 3))
    add_clips(g, data, base)
    finish(g, data, base, mesh_nodes, f'{NAME}', OUT / f'{SPECIES}_game.glb'); jdump(rep, QA / 'lods.json'); print(rep)


if __name__ == '__main__':
    what = sys.argv[1:] or ['hero', 'game']
    if 'hero' in what: hero()
    if 'game' in what: game()
