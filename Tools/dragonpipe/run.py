"""dragonpipe runner:  py run.py <species_age> <step|all|list> [--force]
Resumable: a step is skipped when its stamp (WORK/.done/<step>) exists. Blender steps wait on .blender.lock
(one Blender at a time) and always remove the lock. Logs go to WORK/logs/<step>.log.
Needs species/<species_age>.json (+ <species_age>.rig.json; make it with rig_seed.py and fix by eye with wing_overlay.py)."""
import sys, os, time, subprocess, pathlib
from contextlib import contextmanager, nullcontext

HERE = pathlib.Path(__file__).resolve().parent
LOCK = pathlib.Path(__file__).resolve().parents[2] / '.blender.lock'
@contextmanager
def blender_lock():
    if os.environ.get('DRAGONPIPE_LOCK_HELD') == '1': yield; return                      # caller already holds the lane
    while True:
        try:
            with LOCK.open('x', encoding='utf8') as lock:
                lock.write('dragonpipe')
            break
        except FileExistsError:
            print('waiting for blender lock', flush=True)
            time.sleep(20)
    try:
        yield
    finally:
        LOCK.unlink()


def blender_environment(work):
    scratch = work / 'blender_tmp'
    scratch.mkdir(parents=True, exist_ok=True)
    return dict(os.environ, TEMP=str(scratch), TMP=str(scratch),
                BLENDER_USER_RESOURCES=str(scratch / 'user'),
                PYTHONDONTWRITEBYTECODE='1')
# (step, kind, script, extra argv builder)
STEPS = [('00_ingest', 'py', '00_ingest.py'), ('01_head_probe', 'py', '01_head_probe.py'), ('01b_probes', 'py', 'ortho.py --probe'), ('02a_face_contours', 'py', '02a_face_contours.py'),
         ('02c_mouth_crease', 'py', '02c_mouth_crease.py'), ('02b_face_cut', 'py', '02b_face_cut.py'), ('03_face_parts', 'py', '03_face_parts.py'),
         ('10_skeleton', 'py', '10_skeleton.py'), ('11_overlay', 'py', '11_overlay.py'), ('12_weights', 'py', '12_weights.py'),
         ('19_wing_zero', 'py', '19_wing_zero.py'), ('13_rig_map', 'py', '13_rig_map.py'),
         ('15_clips', 'py', '15_clips.py'), ('20_relax_weights', 'py', '20_relax_weights.py'),
         ('14_pose_test', 'bl', '14_pose_test.py'),
         ('16a_hero_glb', 'py', '16_build_gltf.py hero'), ('bl_lod_bake', 'bl', 'bl_lod_bake.py'), ('17_pack_orm', 'py', '17_pack_orm.py'),
         ('18_fix_lid_texture', 'py', '18_fix_lid_texture.py'), ('16b_game_glb', 'py', '16_build_gltf.py game'), ('bl_fbx', 'bl', 'bl_fbx.py'), ('clip_stretch', 'py', 'clip_stretch.py'), ('clip_stretch_hero', 'py', 'clip_stretch.py')]


def main():
    if len(sys.argv) < 3: print(__doc__); return 1
    species, what = sys.argv[1], sys.argv[2]; force = '--force' in sys.argv
    os.environ['DRAGONPIPE_SPECIES'] = species
    sys.path.insert(0, str(HERE)); import settings as S
    work = pathlib.Path(S.WORK); (work / '.done').mkdir(parents=True, exist_ok=True); (work / 'logs').mkdir(exist_ok=True)
    for d in (S.QA, S.OUT): pathlib.Path(d).mkdir(parents=True, exist_ok=True)
    if what == 'list':
        for s, *_ in STEPS: print(s, 'done' if (work / '.done' / s).exists() else '')
        return 0
    todo = [s for s in STEPS if what in ('all', s[0])]
    if not todo: print('unknown step', what); return 1
    env = blender_environment(work)
    py = sys.executable
    for step, kind, script in todo:
        stamp = work / '.done' / step
        if stamp.exists() and not force and what == 'all': print('skip', step); continue
        parts = script.split(); path = str(HERE / parts[0]); extra = parts[1:]
        out = pathlib.Path(S.OUT); hero = out / f'{species}_hero_rigged.glb'
        if step == 'bl_lod_bake': extra = [str(hero), str(work / 'lod'), '4096']
        if step == 'bl_fbx': extra = [str(out / f'{species}_game.glb'), str(out / f'{species}_game.fbx'), str(S.QA / 'fbx_report.json')]
        if step == 'clip_stretch': extra = [str(out / f'{species}_game.glb'), '--json', str(S.QA / 'clip_stretch_proxy.json')]
        if step == 'clip_stretch_hero': extra = [str(hero), '--edges', '300000', '--json', str(S.QA / 'clip_stretch_hero.json')]
        if step == '14_pose_test': extra = []
        t0 = time.time(); log = work / 'logs' / f'{step}.log'; print('run', step, flush=True)
        with blender_lock() if kind == 'bl' else nullcontext():
            if kind == 'bl' and step != '14_pose_test':
                cmd = [S.BLENDER, '-b', '--factory-startup', '--python-exit-code', '1', '--python', path, '--'] + extra
            else:
                cmd = [py, path] + extra
            with log.open('w') as stream:
                r = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, cwd=HERE, env=env)
        print(f'  {step} exit {r.returncode} {time.time()-t0:.0f}s log {log}')
        if r.returncode: return r.returncode
        stamp.write_text(time.strftime('%Y-%m-%dT%H:%M:%S'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
