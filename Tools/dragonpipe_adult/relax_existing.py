"""Shared stretch + teeth fix for an already rigged GLB, keeping its own skeleton and clips (hatchlings).
usage: py relax_existing.py <species_age> <in_game.glb> <out_game.glb>
RELAX_POSES=1: weights only (no mouth cut, no eyeball shrink: both were done once already) and the mandatory
rig poses of rigposes.py join the clips as solve targets. Works for adults too; species_age may be dragon_j_adult for all."""
import json, os, sys, types
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
species, src, dst = sys.argv[1], Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()
assert src != dst and not dst.exists(), 'write to a new file'
os.environ['DRAGONPIPE_SPECIES'] = species
sys.path.insert(0, str(HERE.parent/'dragonpipe'))
import rig_core as base
from mh_common import read, write, acc, add_acc, jdump
from rig_core import quat
from wing_rule import zero_wing, HEAD_PREFIX
import ctypes as ct

g, data = read(src)
stub = types.ModuleType('adult')
names = [g['nodes'][i]['name'] for i in g['skins'][0]['joints']]
idx = {n: i for i, n in enumerate(names)}
nb = len(names)
node = {j: i for i, j in enumerate(g['skins'][0]['joints'])}
par = np.full(nb, -1)
for j, i in node.items():
    for c in g['nodes'][j].get('children', []):
        if c in node:
            par[node[c]] = i
assert (par < np.arange(nb)).all()
from glbskin import qmat
local = np.tile(np.eye(4), (nb, 1, 1))
for j, i in node.items():
    n = g['nodes'][j]
    local[i, :3, :3] = qmat(np.array(n.get('rotation', [0, 0, 0, 1]), float))
    local[i, :3, 3] = n.get('translation', [0, 0, 0])
inv = acc(g, data, g['skins'][0]['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1).astype(float)
H = np.linalg.inv(inv)[:, :3, 3]
frames = {a['name']: max(g['accessors'][s['input']]['count'] for s in a['samplers'])-1 for a in g['animations']}
ground = float(H[0, 1])
native = ct.CDLL(str(HERE/'native.dll'))
def call(fn, *args):
    vals = []
    for a in args:
        if isinstance(a, np.ndarray):
            assert a.flags.c_contiguous
            a = ct.c_void_p(a.ctypes.data)
        elif isinstance(a, float):
            a = ct.c_float(a)
        vals.append(a)
    getattr(native, fn)(*vals)
stub.__dict__.update(np=np, json=json, sys=sys, os=os, ct=ct, Path=Path, base=base, read=read, write=write, acc=acc, add_acc=add_acc,
                     jdump=jdump, quat=quat, zero_wing=zero_wing, HEAD_PREFIX=HEAD_PREFIX, names=names, idx=idx, nb=nb, par=par,
                     local=local, inv=inv, H=H, frames=frames, ground=ground, call=call, native=native, species=species, cfg={}, eyes={},
                     loops=set(), out=dst.parent, qa=dst.parent, scale=float((H[idx['pelvis'], 1]-ground)/.415))
sys.modules['adult'] = stub
from pipeline import load_mesh, sample_tracks, refine, weld, audit, split, replace, repair_lod
from panels import fit_panel

dst.parent.mkdir(parents=True, exist_ok=True)
scale = stub.scale
tracks = sample_tracks(g, data)
POSES = os.environ.get('RELAX_POSES') == '1'
if POSES:
    from glbskin import GlbRig
    from rigposes import pose_tracks
    import pipeline
    pipeline.rebind = lambda p, j: None      # the spine is already split in a finished adult
    tracks.update({k: np.ascontiguousarray(m[:, :, :3], dtype='f') for k, m in pose_tracks(GlbRig(src)).items()})
line = None if POSES else base.CFG['mouth'].get('open', {}).get('line')
if not line and not POSES:      # closed sculpt: the cut lip rim, side view
    rim = np.load(base.WORK/'face_rims.npz')['mouth_0']
    z = np.linspace(rim[:, 2].min(), rim[:, 2].max(), 12)
    line = [[a, float(rim[np.abs(rim[:, 2]-a) <= (z[1]-z[0]), 1].mean())] for a in z]
jaws = [i for i, n in enumerate(names) if n == 'jaw' or n.startswith(('lip_lower', 'tongue'))]
report = {}
for i, mesh in enumerate(g['meshes']):
    p, j, w, f = load_mesh(g, data, i)
    if i == 0:
        proxy = (p.copy(), j.copy(), w.copy())
    else:
        j, w = repair_lod(p, j, w, proxy)
    if POSES: 
        from floaters import floaters
        air = floaters(p, f, .02)[0]      # shards that hang in the air next to a wing
        p2, j2, w2, f2, mouth = p.copy(), j.copy(), w.copy(), f[~air], dict(added_vertices=0, floating_triangles=int(air.sum()))
    else:
        keep, p2, j2, w2, f2, mouth = split(p, j, w, f.copy(), jaws, idx['head'], idx['jaw'], line, scale)
        mouth.pop('fixed')
    p2, j2, w2, f2 = [np.ascontiguousarray(x) for x in (p2, j2.astype(np.uint16), w2.astype('f'), f2.astype('i'))]
    # Lid shells clear the ball by 1-2 mm; after decimation their chords cut into it. Shrink the ball, not the lids.
    fm = {} if POSES else json.loads((base.WORK/'face_meta.json').read_text())['eyes']
    dom = j2[np.arange(len(j2)), w2.argmax(1)]
    for side in fm:
        ball = dom == idx['eye_'+side]
        c = np.array(fm[side]['center'], 'f')
        ball &= np.linalg.norm(p2-c, axis=1) < fm[side]['radius']*1.004
        p2[ball] = c+(p2[ball]-c)*.97
    first, ids, e = weld(p2, f2)
    before = {k: audit(p2[first], j2[first], w2[first], e, m)[0] for k, m in tracks.items()}
    j2, w2 = refine(p2, j2, w2, f2, tracks, False, False)
    J, W = j2[first].copy(), w2[first].copy()
    lab = J[np.arange(len(J)), W.argmax(1)]
    # Transition vertices that legitimately kept a wing share are not wing-free head vertices.
    wing_share = (np.array([n.startswith('wing_') for n in names])[J]*W).sum(1)
    head_only = np.array([n.startswith(HEAD_PREFIX) for n in names])[lab] & (wing_share == 0)
    J, W = fit_panel(p2[first], J, W, e, tracks, head_only.astype(np.uint8))
    j2, w2 = J[ids], W[ids]
    after = {k: audit(p2[first], J, W, e, m)[0] for k, m in tracks.items()}
    report[mesh['name']] = dict(mouth=mouth, clips={k: dict(percent=float(100*(r > 3).mean()), maximum=float(r.max()),
        before_percent=float(100*(before[k] > 3).mean()), before_maximum=float(before[k].max())) for k, r in after.items()})
    print(mesh['name'], 'worst', round(max(float(r.max()) for r in before.values()), 1), '->', round(max(float(r.max()) for r in after.values()), 2),
          'pct', round(max(float(100*(r > 3).mean()) for r in after.values()), 3), flush=True)
    at = mesh['primitives'][0]['attributes']
    swap = {at['JOINTS_0']: j2, at['WEIGHTS_0']: w2, at['POSITION']: p2}
    if mouth.get('floating_triangles'):
        k = mesh['primitives'][0]['indices']
        swap[k] = f2.reshape(-1).astype(acc(g, data, k).dtype)
    if mouth['added_vertices']:
        for name, k in at.items():
            if name not in ('JOINTS_0', 'WEIGHTS_0', 'POSITION'):
                swap[k] = acc(g, data, k)[keep]
        k = mesh['primitives'][0]['indices']
        kind = acc(g, data, k).dtype
        assert len(p2) <= np.iinfo(kind).max
        swap[k] = f2.reshape(-1).astype(kind)
    data = replace(g, data, swap)
write(dst, g, data)
jdump(report, dst.with_suffix('.json'))
