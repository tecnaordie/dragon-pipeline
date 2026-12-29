"""Make the closed eyelids look like the surrounding skin (game GLB basecolor atlas, tiny per-triangle islands).
 1. pool = texels of body triangles in a ring (RING_IN..RING_OUT m) around each eye centre  -> real skin colour + scale grain
 2. every texel of the eyelid triangles gets a random pool texel (3x3 smoothed so it reads as fine grain, not noise)
 3. eye-socket cuff texels (black ring seen around the closed lid) become a darker version (SOCKET_K) of the skin pool
Writes WORK/lod/<species>_basecolor_fixed.png (16_build_gltf game prefers it).
Generic: only needs the LOD glb with _PART, part_ids.json, face_meta eye centres.  usage: py fix_lid_texture.py"""
import sys, json, numpy as np
from pathlib import Path
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from rig_core import *
RING_IN, RING_OUT, SOCKET_K = CFG.get('lid_tex_ring', [0.115, 0.19, 0.72])
LOD = WORK / 'lod'; PART = json.load(open(LOD / 'part_ids.json'))
ids = lambda pre: [v for k, v in PART.items() if k.startswith(pre)]
lid_ids, sock_ids, body_id = ids('Eyelid_'), ids('Eye_socket'), PART[f'{NAME}_Body']
FM = json.load(open(WORK / 'face_meta.json')); EC = [np.array(FM['eyes'][s]['center']) for s in 'LR']
img = Image.open(LOD / f'{SPECIES}_basecolor.png').convert('RGB'); S = img.size[0]; A = np.asarray(img).copy()
masks = {k: Image.new('L', img.size, 0) for k in ('lid', 'sock', 'ring')}; dr = {k: ImageDraw.Draw(v) for k, v in masks.items()}
def poly(d, UV, t): d.polygon([(float(UV[i, 0] * S), float(UV[i, 1] * S)) for i in t], fill=255)
for k in ('proxy', 'lod1', 'lod2', 'lod3'):
    g, b = read(LOD / f'mesh_{k}.glb'); pr = g['meshes'][0]['primitives'][0]; at = pr['attributes']
    P = acc(g, b, at['POSITION']) - OFFSET.astype(np.float32); UV = acc(g, b, at['TEXCOORD_0']); part = np.rint(acc(g, b, at['_PART']).ravel()).astype(int); F = acc(g, b, pr['indices']).reshape(-1, 3)
    pf = part[F[:, 0]]; cen = P[F].mean(1); dE = np.min([np.linalg.norm(cen - c, axis=1) for c in EC], axis=0)
    for t in F[np.isin(pf, lid_ids)]: poly(dr['lid'], UV, t)
    for t in F[np.isin(pf, sock_ids)]: poly(dr['sock'], UV, t)
    for t in F[(pf == body_id) & (dE > RING_IN) & (dE < RING_OUT)]: poly(dr['ring'], UV, t)
    print(k, 'lid', int(np.isin(pf, lid_ids).sum()), 'socket', int(np.isin(pf, sock_ids).sum()), 'ring', int(((pf == body_id) & (dE > RING_IN) & (dE < RING_OUT)).sum()))
M = {k: np.asarray(v) > 0 for k, v in masks.items()}
ring = M['ring'] & ~ndi.binary_dilation(M['lid'] | M['sock'], iterations=3)
ring = ring & (A.astype(float).mean(2) > 25); pool = A[ring]; print('skin pool texels', len(pool), 'median', np.median(pool, 0))

rng = np.random.default_rng(1); pidx = np.argwhere(ring)
def fill(src, mask, k, med=True):
    # per-texel random skin-ring texel (same coords for every map so colour/ORM/normal stay consistent), 3x3 smoothed
    out = np.zeros(src.shape, float); n = int(mask.sum()); rc = pidx[rng.integers(0, len(pidx), n)]; px = src[rc[:, 0], rc[:, 1]].astype(float)
    out[mask] = ((0.6 * np.median(src[ring], 0) + 0.4 * px) if med else px) * k
    sm = ndi.uniform_filter(out, size=(3, 3, 1)); w = ndi.uniform_filter(mask.astype(float), size=3)[..., None]
    return np.where(mask[..., None], sm / np.maximum(w, 1e-3), out)
lid = ndi.binary_dilation(M['lid'], iterations=2); sock = ndi.binary_dilation(M['sock'], iterations=1) & ~lid
print('lid texels', int(lid.sum()), 'socket texels', int(sock.sum()))
# basecolor: lid = skin, socket = darker skin
B = A.copy(); st = rng.bit_generator.state
B[lid] = np.clip(fill(A, lid, 1.0)[lid], 0, 255).astype(np.uint8); B[sock] = np.clip(fill(A, sock, SOCKET_K)[sock], 0, 255).astype(np.uint8)
Image.fromarray(B).save(LOD / f'{SPECIES}_basecolor_fixed.png')
# ORM + normal: the baked lid shell carries the eyeball's low roughness / dark AO / smooth normal => glossy dark dome in the game GLB. Replace with skin texels.
for nm in ('orm', 'normal'):
    src = np.asarray(Image.open(LOD / f'{SPECIES}_{nm}.png').convert('RGB')).copy(); o = src.copy()
    for m_ in (lid, sock): o[m_] = np.clip(fill(src, m_, 1.0, med=False)[m_], 0, 255).astype(np.uint8)
    Image.fromarray(o).save(LOD / f'{SPECIES}_{nm}_fixed.png'); print(nm, 'fixed', 'mean ORM-rough in lid before/after' if nm == 'orm' else '', float(src[lid][:, 1].mean()), float(o[lid][:, 1].mean()))
