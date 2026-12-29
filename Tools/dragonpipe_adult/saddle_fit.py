"""Compute rule-based adult saddle socket (100% seat underside clearance + 8 mm margin)."""
import json
import math
import numpy as np

from pipeline import (HERE, H, base, cfg, idx, load_mesh,
                      mesh_pose, out, qa, read, rx, sample_tracks, species)

TORSO_PREFIX = ('spine_', 'pelvis', 'chest_', 'belly_')


def fit_saddle():
    pipe_dir = base.PROJECT / 'work'
    sizes = json.loads((pipe_dir / 'dragon_saddle/final/saddle_sizes.json').read_text(encoding='utf8'))
    sad_g, sad_b = read(pipe_dir / 'dragon_saddle/final/dragon_saddle_game.glb')
    sad_pr = sad_g['meshes'][0]['primitives'][0]
    sv0 = base.acc(sad_g, sad_b, sad_pr['attributes']['POSITION']).astype(np.float64)

    src_glb = (out / f'{species}_game.glb') if (out / f'{species}_game.glb').exists() else (base.OUT / f'{species}_game.glb')
    g, data = read(src_glb)
    p, j, w, _ = load_mesh(g, data, 0)
    joint_names = [g['nodes'][k]['name'] for k in g['skins'][0]['joints']]
    dom = j[np.arange(len(p)), w.argmax(1)]
    is_torso = np.array([joint_names[d].startswith(TORSO_PREFIX) for d in dom])
    non_wing_neck = np.array([not joint_names[d].startswith(('wing_', 'neck_', 'head', 'jaw', 'horn_', 'ear_frill', 'crest', 'eyelid', 'eye_', 'lip_', 'brow', 'cheek', 'nostril', 'tongue')) for d in dom])

    S = float(cfg.get('saddle', {}).get('dragon_preview_scale', 3.813))
    sp2_z = H[idx['spine_02'], 2]
    torso_band = is_torso & (np.abs(p[:, 2] - sp2_z) < 0.12)
    half_w_world = float(np.percentile(np.abs(p[torso_band, 0]), 95) * S) if torso_band.any() else 0.36
    # Preserve explicit species size_class if configured; otherwise classify torso ribcage width
    prev_cls = cfg.get('saddle_size_class') or ('small' if half_w_world < 0.25 else ('large' if half_w_world > 0.56 else 'medium'))
    size_class = prev_cls
    SZ = float(sizes[size_class]['mesh_scale'])

    sv = sv0 * SZ
    seat_region = (np.abs(sv[:, 0]) < 0.30 * SZ) & (sv[:, 1] > -0.05 * SZ) & (np.abs(sv[:, 2] < 0.50 * SZ))
    seat_region = (np.abs(sv[:, 0]) < 0.30 * SZ) & (sv[:, 1] > -0.05 * SZ) & (np.abs(sv[:, 2]) < 0.50 * SZ)
    seat_pts = sv[seat_region]

    # Station along +Z forward: ahead of thigh_L by (0.45 * SZ + 0.03) m in preview world space, clamped inside thorax
    thigh_z_world = H[idx['thigh_L'], 2] * S
    spine_top_z_world = H[idx['neck_01'], 2] * S - 0.18 * SZ
    cz_world = min(thigh_z_world + 0.45 * SZ + 0.03, spine_top_z_world)

    p_world = p.astype(np.float64) * S
    pts_torso = p_world[is_torso & (p_world[:, 1] > (H[idx['spine_02'], 1] - 0.05) * S)]

    z_bins = np.linspace(-0.38 * SZ, 0.38 * SZ, 11)
    top_samples = []
    for dz in z_bins:
        band = pts_torso[(np.abs(pts_torso[:, 2] - (cz_world + dz)) < 0.055 * SZ) & (np.abs(pts_torso[:, 0]) < 0.26 * SZ)]
        if len(band) >= 5:
            top_samples.append((cz_world + dz, float(np.percentile(band[:, 1], 95))))
    top_samples = np.array(top_samples)
    y0_world = float(np.percentile(top_samples[:, 1], 85))
    A = np.c_[top_samples[:, 0] - cz_world, np.ones(len(top_samples))]
    slope_dydz = float(np.clip(np.linalg.lstsq(A, top_samples[:, 1], rcond=None)[0][0], -0.40, 0.40))
    pitch_deg = -math.degrees(math.atan(slope_dydz))
    R_pitch = rx(pitch_deg)

    z_native = float(round(cz_world / S, 5))
    candidates = [b for b in ('spine_02', 'spine_03') if b in idx]
    parent_bone = min(candidates, key=lambda n: abs(H[idx[n], 2] - z_native))
    parent_joint_idx = joint_names.index(parent_bone)

    # Precompute 2.5 cm XZ max-height grids across rest + key locomotion/flight poses in parent_bone rest space
    CELL = 0.025
    x0_g, z0_g = -0.45 * SZ, cz_world - 0.60 * SZ
    nx_g = int(math.ceil((0.90 * SZ) / CELL)) + 2
    nz_g = int(math.ceil((1.20 * SZ) / CELL)) + 2

    pose_clouds = [p_world[non_wing_neck]]
    try:
        tracks = sample_tracks(g, data)
        for clip_name, fracs in [('idle', [0.5]), ('walk', [0.25, 0.75]), ('wing_flap_loop', [0.5]), ('glide', [0.5])]:
            if clip_name in tracks:
                seq = tracks[clip_name]
                for fr in fracs:
                    fi = int(round((len(seq) - 1) * fr))
                    T_parent = np.eye(4, dtype=np.float64)
                    T_parent[:3, :] = seq[fi, parent_joint_idx]
                    T_inv = np.linalg.inv(T_parent)
                    qp_gltf = mesh_pose(p, j, w, seq[fi])[non_wing_neck].astype(np.float64)
                    qp_rel = (qp_gltf @ T_inv[:3, :3].T + T_inv[:3, 3]) * S
                    pose_clouds.append(qp_rel)
    except Exception:
        pass

    grids = []
    for dp in pose_clouds:
        sub = dp[(dp[:, 0] >= x0_g) & (dp[:, 0] <= -x0_g) & (dp[:, 2] >= z0_g) & (dp[:, 2] <= cz_world + 0.60 * SZ)]
        grid = np.full((nx_g, nz_g), -1e9, dtype=np.float64)
        ix = np.clip(((sub[:, 0] - x0_g) / CELL).astype(int), 0, nx_g - 1)
        iz = np.clip(((sub[:, 2] - z0_g) / CELL).astype(int), 0, nz_g - 1)
        np.maximum.at(grid, (ix, iz), sub[:, 1])
        # Dilate 1 cell (2.5 cm) so triangle interiors between vertices are covered conservatively
        dil = grid.copy()
        for dx_i in (-1, 0, 1):
            for dz_i in (-1, 0, 1):
                xs = slice(max(0, dx_i), nx_g + min(0, dx_i))
                zs = slice(max(0, dz_i), nz_g + min(0, dz_i))
                xd = slice(max(0, -dx_i), nx_g - max(0, dx_i))
                zd = slice(max(0, -dz_i), nz_g - max(0, dz_i))
                dil[xd, zd] = np.maximum(dil[xd, zd], grid[xs, zs])
        grids.append(dil)

    sw_base = seat_pts @ R_pitch.T + np.array([0.0, y0_world, cz_world])
    sx_i = np.clip(((sw_base[:, 0] - x0_g) / CELL).astype(int), 0, nx_g - 1)
    sz_i = np.clip(((sw_base[:, 2] - z0_g) / CELL).astype(int), 0, nz_g - 1)
    max_surf_y = np.max([gr[sx_i, sz_i] for gr in grids], axis=0)
    valid = max_surf_y > -1e8
    raw_pen = float((max_surf_y[valid] - sw_base[valid, 1]).max()) if valid.any() else 0.0
    lift_world = max(0.0, raw_pen) + 0.008  # 100% seat clearance + 8 mm margin
    final_pen = max(0.0, float((max_surf_y[valid] - (sw_base[valid, 1] + lift_world)).max())) if valid.any() else 0.0

    y_native = float(round((y0_world + lift_world) / S, 5))

    saddle_cfg = dict(
        socket_bone='saddle_socket',
        parent_bone=parent_bone,
        size_class=size_class,
        dragon_preview_scale=S,
        pos_gltf_m=[0.0, y_native, z_native],
        pitch_deg=float(round(pitch_deg, 3)),
        lift_world_m=float(round(lift_world, 4)),
        max_seat_penetration_mm=float(round(final_pen * 1000, 2)),
        torso_halfwidth_world_m=float(round(half_w_world, 4)),
    )
    cfg_path = HERE / 'species' / f'{species}.json'
    raw_cfg = json.loads(cfg_path.read_text(encoding='utf8'))
    raw_cfg['saddle'] = saddle_cfg
    cfg_path.write_text(json.dumps(raw_cfg, indent=2) + '\n', encoding='utf8')
    (qa / 'saddle_socket.json').write_text(json.dumps(saddle_cfg, indent=2) + '\n', encoding='utf8')
    print('saddle_fit', species, saddle_cfg, flush=True)
    return saddle_cfg
