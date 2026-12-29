"""Inspect the actual game GLB at every authored frame and every LOD."""
from pathlib import Path

import numpy as np

from pipeline import audit, call, idx, jdump, load_mesh, mesh_pose, names, out, qa, read, sample_tracks, species, weld


def textures():
    g, data = read(out / f'{species}_game.glb')
    material = g['materials'][0]
    pbr = material['pbrMetallicRoughness']
    roles = {'basecolor': pbr['baseColorTexture'], 'normal': material['normalTexture'],
             'orm': pbr['metallicRoughnessTexture']}
    assert roles['orm']['index'] == material['occlusionTexture']['index']
    for role, info in roles.items():
        image = g['images'][g['textures'][info['index']]['source']]
        assert image['mimeType'] == 'image/png'
        view = g['bufferViews'][image['bufferView']]
        start = view.get('byteOffset', 0)
        raw = memoryview(data)[start:start + view['byteLength']]
        assert bytes(raw[:8]) == b'\x89PNG\r\n\x1a\n'
        dest = out / f'{species}_{role}.png'
        dest.write_bytes(raw)
        assert dest.read_bytes() == raw


def lod_check():
    g, data = read(out / f'{species}_game.glb')
    tracks = sample_tracks(g, data)
    levels = {}
    for i, mesh in enumerate(g['meshes']):
        p, j, w, f = load_mesh(g, data, i)
        first, ids, edges = weld(p, f)
        assert np.array_equal(j, j[first][ids]) and np.allclose(w, w[first][ids])
        checks = {}
        for name, matrices in tracks.items():
            ratios, spike, height = audit(p[first], j[first], w[first], edges, matrices)
            assert np.isfinite(ratios).all() and np.isfinite(spike).all()
            worst = int(ratios.argmax())
            checks[name] = dict(maximum=float(ratios[worst]), percent=float(100 * (ratios > 3).mean()),
                                over3=int((ratios > 3).sum()), edges=len(edges), frames=len(matrices),
                                worst_edge=first[edges[worst]].tolist(), min_height_m=float(height.min()),
                                spike_max_mm=float(spike.max() * 1000))
        levels[mesh['name']] = checks
        print(mesh['name'], 'peak ratio', max(c['maximum'] for c in checks.values()), flush=True)
    jdump(levels, qa / 'stretch_lods.json')
    # A wrong but smooth weight field passes the stretch test and still throws the body through the floor.
    return all(c['maximum'] < 5 and c['percent'] < .1 and c['min_height_m'] > -.01 for checks in levels.values() for c in checks.values())


def sleep_contacts():
    """Count actual triangle crossings between separated anatomical surfaces."""
    g, data = read(out / f'{species}_game.glb')
    p, j, w, faces = load_mesh(g, data, 0)
    seq = sample_tracks(g, data)['sleep']
    dominant = j[np.arange(len(j)), w.argmax(1)]
    groups = dict(fan=('wing_finger', 'wing_hand', 'wing_membrane'),
                  head=('head', 'jaw', 'eye', 'lip', 'horn', 'tongue', 'nostril'),
                  tail=('tail_',), paw=('hand_', 'foot_', 'toe_', 'claw_', 'ball_'),
                  trunk=('spine_', 'pelvis', 'chest_', 'belly_'))
    surfaces = {}
    for name, prefixes in groups.items():
        selected = np.array([bone.startswith(prefixes) for bone in names])[dominant]
        surfaces[name] = np.ascontiguousarray(faces[selected[faces].all(1)])
    result = {}
    for part, other in [('head','paw'), ('head','tail'), ('head','trunk'), ('fan','head'),
                        ('fan','tail'), ('fan','paw'), ('fan','trunk'), ('tail','paw')]:
        a, b = surfaces[part], surfaces[other]
        def hits(points):
            flags = np.zeros(len(a), np.int32)
            call('intersect', points, len(a), a, len(b), b, flags)
            return flags.astype(bool)
        baseline = hits(p)
        result[f'{part}/{other}'] = {
            'rest': int(baseline.sum()),
            'new_crossing_faces': {str(frame): int((hits(mesh_pose(p,j,w,seq[frame])) & ~baseline).sum())
                                   for frame in [0, 30, 60, 90, 120]}}
    jdump(result, qa / 'sleep_contacts.json')
    print(result, flush=True)
    return result
