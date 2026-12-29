"""Edit species/<sp>.json (or <sp>.rig.json with --rig): py cfg_set.py <sp> [--rig] a.b.c=<json value> ...   ('L'/'R' mirrored gaze: use eyes.L... and eyes.R... separately)"""
import sys, json, pathlib
a = sys.argv[1:]; rig = '--rig' in a; a = [x for x in a if x != '--rig']
f = pathlib.Path(__file__).resolve().parent / 'species' / (a[0] + ('.rig.json' if rig else '.json')); c = json.load(open(f))
for kv in a[1:]:
    k, v = kv.split('=', 1); keys = k.split('.'); d = c
    for q in keys[:-1]: d = d.setdefault(q, {})
    d[keys[-1]] = json.loads(v)
json.dump(c, open(f, 'w'), indent=2); print('ok')
