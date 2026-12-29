# dragon-pipeline

Turns a raw dragon mesh into a rigged, animated, game-ready model. One command runs the whole chain. Python and Blender.

![Walk, wing flap and roar clips on three dragons](showcase.gif)

*Clips produced by the pipeline: one hatchling from the test run of this repository, two adults from earlier development runs.*

**Runs fully on your computer.** No API, account, token or internet connection is needed.

## Step by step, in pictures

**1. Measure the raw mesh.** The tool finds the spine (red), legs (green), head (teal) and wings (blue). Front, side and top view, young dragon:

![Measurement of a young dragon](images/measure_young.jpg)

The same tool on an adult. The wing root guess (purple) sits too high here and needs a manual fix:

![Measurement of an adult dragon](images/measure_adult.jpg)

**2. Build the skeleton.** Joints seeded from the measurement, drawn over the model for checking:

![Skeleton drawn over the model](images/skeleton.jpg)

**3. Test the result.** The pipeline poses the finished rig and renders it: wings open, sit, roar, neck turns, tail curl, mouth and blink.

![Pose test of the rigged dragon](images/pose_test.jpg)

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

The joints are measured for you; the eyes and mouth you set by eye. From `Tools/dragonpipe`:

1. Create the settings file (`3` = wing fingers):
   `python new_species.py my_hatchling models/dragon.glb 3`
2. Set the eye and mouth positions in `species/my_hatchling.json`.
3. Measure the body. Check the overlay pictures it writes:
   `python ../dragonforge/measure_model.py ../../models/dragon.glb ../../work/my_hatchling/measure 3`
4. Turn the measurement into a joint file. Set the `DRAGONPIPE_SPECIES` environment variable to `my_hatchling`, then:
   `python rig_seed.py ../../work/my_hatchling/measure/measure.json`
   `python rigpatch_auto.py my_hatchling`
   `python rig_patch.py my_hatchling`
5. `python run.py my_hatchling all`, then look at `work/my_hatchling/qa/overlay_sheet.png`. To check the wings, run `python wing_overlay.py`.
6. Correct the joints in `species/my_hatchling.rig.json` and rerun with `--force`.

The measurement gives a first guess, not a finished rig.

The numbers in the example files belong to one particular mesh. No model or texture is included.

## Animations

Made by the main run (all 12 produced in the test run):

| Clip | Length | What it is |
|---|---|---|
| `idle` | 3.0 s | standing, breathing |
| `walk` | 1.0 s | walk cycle |
| `run` | 0.6 s | run cycle |
| `sleep` | 4.0 s | sleeping loop |
| `roar` | 2.0 s | roar |
| `wing_flap_loop` | 0.8 s | wing beat loop |
| `takeoff` | 1.5 s | leaving the ground |
| `glide` | 2.0 s | gliding |
| `land` | 1.5 s | landing |
| `eat_headshake` | 2.5 s | eating, head shake |
| `tail_wag` | 1.3 s | tail wag |
| `blink` | 0.4 s | blink |

Lengths are for a young dragon. Adults use the same clips at a slower pace.

Extra clips, added to a finished model by separate scripts (not part of the main run, **not tested** from this repository):

| Script | Clips |
|---|---|
| `dragonpipe/more_clips.py` (adults) | `dive`, `hover`, `bank_l`, `bank_r` |
| `dragonpipe/more_clips.py` (young) | `pounce`, `scared`, `whine`, `sniff`, `sit` |
| `dragonpipe_adult/rest_clips.py` | `sit_down`, `sit`, `lie_down`, `lie`, `wake` |
| `dragonpipe_adult/idle2.py` | `idle2`, `idle3`, `idle4` (wings folded in different ways) |
| `dragonpipe_adult/adult_sleep.py` | a curled sleep built from the adult's own proportions |

Each script explains its arguments at the top of the file. Set `DRAGONPIPE_SPECIES` to your settings name before running them.

## Adult dragons

`Tools/dragonpipe_adult` builds on the model and helpers of `Tools/dragonpipe` and adds what a large, rideable dragon needs:

| Area | Scripts |
|---|---|
| Build and check | `run.py`, `pipeline.py`, `adult.py`, `proof.py`, `delivery.py` |
| Saddle: 6 extra bones and seat placement | `saddle_fit.py`, `adult_sockets.py` |
| Eyes, eyelids and teeth | `adult_eyes.py`, `adult_teethcut.py`, `mouth.py` |
| Wing bones on the visible wing struts | `strut_trace.py`, `strut_rig.py`, `strut_overlay.py` |
| Folded wings | `fold_solve.py`, `fold_tight.py`, `wing_floor.py`, `fold_check.py` |
| Legs and gait | `legs.py`, `gait_fix.py`, `leg_check.py` |
| Clean-up of a finished model | `adult_neckclean.py`, `adult_spotclean.py`, `adult_mixweights.py` |
| Sleep pose search | `sleep_fit.py`, `collide_fit.py`, `overlap_fit.py` |

### Build an adult

Run the main pipeline first, then the adult steps:

1. Build `native.dll` in `Tools/dragonpipe_adult` from an "x64 Native Tools" prompt:
   `cl /std:c++17 /LD /O2 /EHsc native.cpp /Fe:native.dll` (checked with Visual Studio 2022).
2. Put your adult model at `models/adult.glb`.
3. In `Tools/dragonpipe`: `python run.py example_adult all`
4. In `Tools/dragonpipe_adult`: `python run.py example_adult game hero check`
5. Set `DRAGONPIPE_SPECIES=example_adult`, then make the sleep clip:
   `python adult_sleep.py example_adult <in_game.glb> <out_game.glb>`

Results are in `work/example_adult/final_v2/`. Do not skip step 5: the sleep clip from step 4 tears the wings apart.

![Adult sleep pose after step 5](images/adult_sleep.jpg)

Steps 3 to 5 were run from this repository on one model.

**Not tested:** the saddle and all other scripts in the table. The saddle needs a saddle size file that is not included, so the example settings have no `saddle` entry.

## How it works

1. Ingests the mesh and measures it (`Tools/dragonforge` finds the spine, neck, tail, legs and wings).
2. Cuts open the eyes and mouth and adds eyeballs, gums, tongue and teeth.
3. Builds the skeleton from the joint file.
4. Solves skin weights, then relaxes them until the clips stop stretching.
5. Generates the animation clips and renders a pose test.
6. Bakes the low-poly proxy and LODs, then exports glTF and FBX.

It is a fixed chain of steps.

## Status

- `Tools/dragonpipe` (young dragons): run end to end from this repository on one model, all 22 steps, about 35 minutes.
- `Tools/dragonforge` and the joint seeding: run from this repository on one model, up to the skeleton overlay.
- `Tools/dragonpipe_adult`: build and sleep clip run on one adult model; saddle and the other tools not tested.
- Tested on Windows only.

## Licence

MIT, see `LICENSE`.
