"""Measure a raw dragon mesh: spine, neck, tail, legs and wing landmarks. numpy/scipy only, no Blender.
usage: python measure_model.py <model.glb> <out_dir> [wing_fingers] [facing: auto|+Z|-Z|+X|-X]
Writes <out_dir>/measure.json (input of ../dragonpipe/rig_seed.py) and overlay PNGs to check by eye."""
import json, sys
import measure


class Job:
    """the two things measure.run_measure asks for"""
    def __init__(self, params): self.params = params
    def save_params(self, p): self.params = p


if len(sys.argv) < 3: sys.exit(__doc__)
model, out = sys.argv[1], sys.argv[2]
job = Job(dict(measure=dict(wing_fingers=int(sys.argv[3]) if len(sys.argv) > 3 else 4),
               axes=dict(forward=sys.argv[4] if len(sys.argv) > 4 else 'auto')))
info, gate = measure.ingest(model, out, job.params)
if gate == 'fail': sys.exit(f'cannot use this mesh: {info["problems"]}')
metrics, gate = measure.run_measure(job, out, out)
print(json.dumps(dict(gate=gate, metrics=metrics), indent=1))
print(f'wrote {out}/measure.json. Look at the PNGs next to it before you use it.')
