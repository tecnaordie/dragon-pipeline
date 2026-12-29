# dragon-pipeline

Turns a raw AI-generated dragon mesh into a rigged, animated, game-ready model. One command runs the whole chain. Python and Blender.

![Walk, wing flap and roar clips on three dragons](showcase.gif)

*Clips produced by the pipeline: one hatchling from the test run of this repository, two adults from earlier development runs.*

**Runs fully on your computer.** No API, account, token or internet connection is needed.

## What you get

For one input mesh:

| Output | Content |
|---|---|
| `*_hero_rigged.glb` | full-resolution model with skeleton and weights |
| `*_game.glb`, `*_game.fbx` | low-poly proxy and LODs with animation clips: idle, walk, run, sleep, roar, wing flap, takeoff, glide, land, eat, tail wag, blink |
| `rig_map.md`, `skeleton.json` | which bone belongs to which chain |
| `qa/` | pose test renders and a report of triangle stretching per clip |

## Setup

1. Install Python 3.12 and Blender 5.x.
2. `pip install -r requirements.txt`
3. If `blender` is not on your PATH, set the `BLENDER` environment variable to the Blender executable.

## Run

Put your model at `models/dragon.glb` and a reference image at `ref/turnaround.png`, then:

```bash
cd Tools/dragonpipe
python run.py example_hatchling all      # run everything
python run.py example_hatchling list     # show which steps are done
python run.py example_hatchling 12_weights --force    # rerun one step
```

Results are written to `work/<name>/`. Finished steps are skipped on the next run. A failed step stops the run and leaves a log in `work/<name>/_work/logs/`.

## Add your own dragon

The model must be a four-legged dragon with two wings, a tail and a face that can open, Y-up and facing +Z. Other creatures need code changes. It does not rig humans.

This part is done by eye. The pipeline cannot guess where your dragon's eyes and joints are.

1. `python new_species.py my_hatchling models/dragon.glb 3` creates the settings file (`3` = wing fingers).
2. Set the eye and mouth positions in `species/my_hatchling.json`.
3. Set the joint positions in `species/my_hatchling.rig.json`. Start from the example file.
4. Run the pipeline, then look at the overlay images in `work/my_hatchling/qa/`. To check the wings, set `DRAGONPIPE_SPECIES=my_hatchling` and run `python wing_overlay.py`.
5. Correct the joints and rerun with `--force`.

`rig_seed.py` can seed the joints from a landmark file (`measure.json`, `landmarks_glb`). The tool that writes that file is not included.

The numbers in the example files belong to one particular mesh. No model or texture is included.

## How it works

1. Ingests the mesh and measures it.
2. Cuts open the eyes and mouth and adds eyeballs, gums, tongue and teeth.
3. Builds the skeleton from the joint file.
4. Solves skin weights, then relaxes them until the clips stop stretching.
5. Generates the animation clips and renders a pose test.
6. Bakes the low-poly proxy and LODs, then exports glTF and FBX.

It is a fixed chain of steps, not an AI agent.

## Status

- `Tools/dragonpipe` (young dragons): run end to end from this repository on one model, all 22 steps, about 35 minutes.
- `Tools/dragonpipe_adult` (adult dragons, saddle fitting, folded wings): included as is, **not tested** from this repository. `native.cpp` is a Windows helper you have to compile yourself.
- Tested on Windows only.

## Licence

MIT, see `LICENSE`.
