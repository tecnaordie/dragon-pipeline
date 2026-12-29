"""Fit noisy membrane weights against posed one-ring neighbours on the game LODs."""
import numpy as np
from pipeline import (audit, base, call, idx, load_mesh, names, nb, out, read, sample_tracks,
                      samples, scale, species, weld, write, acc, mesh_pose, HEAD_PREFIX, zero_wing)


def fit_panel(p, j, w, edges, tracks, orig_mask=None):
    probes = samples(tracks, 9)
    wing = np.array([n.startswith('wing_') for n in names], dtype=np.uint8)
    if orig_mask is None:
        dominant = j[np.arange(len(p)), w.argmax(axis=1)]
        mask = np.array([n.startswith(HEAD_PREFIX) for n in names], dtype=np.uint8)[dominant]
    else:
        mask = np.ascontiguousarray(orig_mask, dtype=np.uint8)
    neighbours = [[] for _ in p]
    for a,b in edges:
        neighbours[a].append(b)
        neighbours[b].append(a)
    all_keys = np.concatenate(list(tracks.values()))
    frames = np.stack([mesh_pose(p,j,w,m) for m in all_keys])
    for iteration in range(12):
        _, spikes, _ = audit(p, j, w, edges, probes)
        active = np.flatnonzero(spikes > .004*scale)
        if not len(active):
            break
        points = np.stack([mesh_pose(p, j, w, m) for m in probes])
        old_j, old_w = j.copy(), w.copy()
        for v in active:
            near = neighbours[v]
            # Retain the rest offset of the centre relative to the local patch.
            delta = p[v] - p[near].mean(axis=0)
            rot = np.einsum('tskab,sk->tab', probes[:,old_j[near],:,:3], old_w[near])/len(near)
            target = points[:,near].mean(axis=1) + rot @ delta
            prior = np.bincount(old_j[near].ravel(), old_w[near].ravel(), minlength=nb)/len(near)
            np.add.at(prior, old_j[v], .25*old_w[v])
            if mask[v]:
                prior[wing > 0] = 0
            bones = np.flatnonzero(prior)
            bones = bones[np.argsort(-prior[bones])[:4]]
            # Constrained least squares with a unit sum. Drop a negative
            # coefficient and refit on the resulting face of the simplex.
            while len(bones)>1:
                candidates = (probes[:,bones] @ np.r_[p[v],np.float32(1)]).transpose(0,2,1).reshape(-1,len(bones))
                A = candidates[:,:-1] - candidates[:,[-1]]
                b = target.ravel() - candidates[:,-1]
                penalty = .0005 * len(probes) * scale**2
                # Prefer the original field when two bone trajectories coincide.
                weights = np.linalg.solve(A.T@A + np.eye(len(bones)-1)*penalty,
                                          A.T@b + penalty*prior[bones[:-1]]/prior[bones].sum())
                weights = np.r_[weights, 1-weights.sum()]
                if weights.min()>=0:
                    break
                bones = np.delete(bones, weights.argmin())
            if len(bones)==1:
                weights=np.ones(1)
            candidate=np.einsum('tbj,b->tj', all_keys[:,bones] @ np.r_[p[v],np.float32(1)], weights)
            ring=frames[:,near]
            original=np.linalg.norm(frames[:,v,None]-ring,axis=2)
            rest_d=np.linalg.norm(p[v]-p[near],axis=1)
            limit=np.minimum(np.maximum(original,rest_d*2.5),rest_d*3.8)
            if np.any(np.linalg.norm(candidate[:,None]-ring,axis=2)>limit+1e-7):
                continue
            if candidate[:,1].min() < min(frames[:,v,1].min(),p[:,1].min()):
                continue
            j[v]=0
            w[v]=0
            j[v,:len(bones)]=bones
            w[v,:len(bones)]=weights
            frames[:,v]=candidate
        if iteration in (0,5,11):
            print('panel iteration',iteration+1,'vertices',len(active),'peak mm',round(spikes.max()*1000,1),flush=True)
    # Relax residual high-strain seam neighbourhoods across all authored frames
    # using the original geodesic head/neck mask so transition skin keeps smooth gradients.
    r_base, _, _ = audit(p, j, w, edges, all_keys)
    best_j, best_w = j.copy(), w.copy()
    best_max = float(r_base.max())
    if best_max > 3.5:
        act_v = np.zeros(len(p), bool)
        act_v[edges[r_base > 2.8]] = True
        for _ in range(4):
            act_v[edges[act_v[edges].any(1)]] = True
        loc_e = np.ascontiguousarray(edges[act_v[edges].any(1)])
        for lim in (4.2, 3.8, 3.5):
            cand_j, cand_w = j.copy(), w.copy()
            call('project', p, cand_j, cand_w, len(loc_e), loc_e, nb, len(all_keys), all_keys, mask, wing, 80, float(lim))
            r_cand, _, _ = audit(p, cand_j, cand_w, edges, all_keys)
            cand_max = float(r_cand.max())
            cand_pct = float(100.0 * (r_cand > 3.0).mean())
            if cand_max < best_max and cand_pct < 0.1:
                best_max = cand_max
                best_j, best_w = cand_j, cand_w
    j, w = best_j, best_w
    assert not np.any((w > 0) & (wing[j] > 0) & (mask[:, None] > 0))
    return j,w


def repair():
    path=out/f'{species}_game.glb'
    g,raw=read(path)
    g_src,raw_src=read(base.OUT/f'{species}_game.glb')
    remap=np.array([idx[n] for n in base.names],np.uint16)
    data=bytearray(raw)
    tracks=sample_tracks(g,data)
    for i,mesh in enumerate(g['meshes']):
        p,j,w,f=load_mesh(g,data,i)
        first,ids,edges=weld(p,f)
        _,j0,w0,_=load_mesh(g_src,raw_src,i)
        j0_rem=remap[j0[first]]
        lab0=j0_rem[np.arange(len(first)),w0[first].argmax(axis=1)]
        orig_mask=np.array([n.startswith(HEAD_PREFIX) for n in names],dtype=np.uint8)[lab0]
        J,W=fit_panel(p[first],j[first],w[first],edges,tracks,orig_mask)
        assert np.allclose(W.sum(axis=1),1,atol=2e-6) and np.isfinite(W).all()
        attrs=mesh['primitives'][0]['attributes']
        acc(g,data,attrs['JOINTS_0'])[:]=J[ids]
        acc(g,data,attrs['WEIGHTS_0'])[:]=W[ids]
    write(path,g,data)
