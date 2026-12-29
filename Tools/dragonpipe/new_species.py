"""Create species/<sp>.json from the example_hatchling template (face/anim defaults) and render gridded probes.
usage: py new_species.py <species_age> <raw glb rel path> <wing_fingers> [ref png rel path]
Then: set eyes/mouth by eye from WORK/probe/*.png, seed rig with rig_seed.py."""
import sys, json, struct, pathlib, subprocess, os
HERE = pathlib.Path(__file__).resolve().parent; PROJ = HERE.parents[1]
sp, glb, nf = sys.argv[1], sys.argv[2], int(sys.argv[3])
age = sp.rsplit('_', 1)[1]
cfg = json.load(open(HERE / 'species' / 'example_hatchling.json'))
raw = PROJ / glb
with open(raw, 'rb') as f:
    f.read(12); ln, _ = struct.unpack('<II', f.read(8)); j = json.loads(f.read(ln))
pos = [a for m in j['meshes'] for p in m['primitives'] for a in [j['accessors'][p['attributes']['POSITION']]]]
ymin = min(a['min'][1] for a in pos)
base = f'work/{sp}'
cfg.update(src=glb, ref=sys.argv[4] if len(sys.argv) > 4 else cfg['ref'], work_dir=base + '/_work', out_dir=base + '/final', ground_y=ymin,
           name=''.join(w.capitalize() for w in sp.split('_')), wing_fingers=nf)
out = HERE / 'species' / f'{sp}.json'
if out.exists(): print('exists', out); sys.exit(1)
out.write_text(json.dumps(cfg, indent=2)); print('wrote', out, 'ground_y', ymin)
