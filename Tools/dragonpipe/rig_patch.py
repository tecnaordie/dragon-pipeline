"""Merge species/<sp>.rigpatch.json (by-eye rig parts, recorded) into species/<sp>.rig.json.  usage: py rig_patch.py <sp>
Patch keys: top-level rig keys (replaced), 'L' (merged per key), 'wing' (merged per key)."""
import sys, json, pathlib
d = pathlib.Path(__file__).resolve().parent / 'species'; sp = sys.argv[1]
r = json.load(open(d / f'{sp}.rig.json')); p = json.load(open(d / f'{sp}.rigpatch.json'))
for k, v in p.items():
    if k in ('L', 'wing'): r.setdefault(k, {}).update(v)
    else: r[k] = v
json.dump(r, open(d / f'{sp}.rig.json', 'w'), indent=1); print('patched', sp)
