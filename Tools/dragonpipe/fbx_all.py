"""Re-export game FBX files next to their GLB and check the reimport. usage: DRAGONPIPE_SPECIES=dragon_j_adult py fbx_all.py <model>...   (FINAL=final_v3 for another delivery folder)"""
import os, sys, json, subprocess, pathlib
from run import blender_environment, blender_lock
import settings as S
from mh_common import read
TMP = pathlib.Path(__file__).resolve().parents[1]/'tmp'/'fbx'; TMP.mkdir(parents=True, exist_ok=True)
for m in sys.argv[1:]:
    d = S.PROJECT/'work'/m/os.environ.get('FINAL', 'final_v2'); new = TMP/f'{m}_game.fbx'; rep = d/f'{m}_game_fbx_report.json'
    with blender_lock(), (TMP/f'{m}.log').open('w') as log:
        r = subprocess.run([S.BLENDER, '-b', '--factory-startup', '--python-exit-code', '1', '--python', str(S.SCRIPTS.parent/'dragonpipe_adult/roundtrip.py'), '--',
                            str(d/f'{m}_game.glb'), str(new), str(rep)], cwd=TMP, stdout=log, stderr=subprocess.STDOUT, env=blender_environment(TMP))
    i = json.loads(rep.read_text()) if r.returncode == 0 else {}
    ok = i.get('armatures') == 1 and len(i.get('meshes', [])) == 4 and len(i.get('actions', [])) == len(read(d/f'{m}_game.glb')[0]['animations'])
    if ok: new.replace(d/new.name)
    print(m, 'OK' if ok else 'FAILED', i.get('bones'), 'bones, sockets', len(i.get('socket_bones', [])), flush=True)
