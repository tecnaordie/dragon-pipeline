"""Contact sheet of a clip: rows = views, columns = frames, rendered from the game GLB (one mesh) in Blender (takes the lock).
usage: py contact_sheet.py <species_age> <clip> [nframes=8] [views=front,side,top] [ortho=2.4] [mesh=Proxy] [target=0,0.65,0.15]  -> qa/sheets/sheet_<clip>.png"""
import sys, os, json, subprocess, pathlib
from run import blender_environment, blender_lock
import numpy as np
sp, clip = sys.argv[1], sys.argv[2]; nf = int(sys.argv[3]) if len(sys.argv) > 3 else 8
views = (sys.argv[4] if len(sys.argv) > 4 else 'front,side,top').split(','); ortho = float(sys.argv[5]) if len(sys.argv) > 5 else 2.4
mesh = sys.argv[6] if len(sys.argv) > 6 else 'Proxy'; target = [float(x) for x in (sys.argv[7] if len(sys.argv) > 7 else '0,0.65,0.15').split(',')]
os.environ['DRAGONPIPE_SPECIES'] = sp; HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import settings as S
from PIL import Image
DIR = {'front': [0.0, 0.25, 1], 'side': [1, 0.2, 0.02], 'top': [0, 1, 0.02], 'q34': [0.8, 0.3, 1], 'headfront': [0.1, 0.05, 1], 'headside': [1, 0.1, 0.1], 'head34': [0.7, 0.2, 1]}
NFR = {'idle': 90, 'walk': 32, 'run': 20, 'sleep': 120, 'roar': 60, 'wing_flap_loop': 24, 'takeoff': 45, 'glide': 60, 'land': 45, 'eat_headshake': 75, 'tail_wag': 40, 'blink': 12}
glb = pathlib.Path(S.OUT) / f'{sp}_game.glb'; out = pathlib.Path(S.QA) / 'sheets'; out.mkdir(exist_ok=True)
n = NFR[clip]; loop = clip not in ('roar', 'takeoff', 'land', 'eat_headshake', 'blink')
fr = np.linspace(0, n if loop else n - 1, nf, endpoint=not loop).round().astype(int).clip(0, n - 1)
hide = [h for h in ('Proxy', 'LOD1', 'LOD2', 'LOD3') if h != mesh]
shots = [dict(name=f'{clip}_{v}_{i}', clip=clip, t=float(f) / 30, target=target, dir=DIR[v], ortho=ortho, res=[420, 340]) for v in views for i, f in enumerate(fr)]
jp = pathlib.Path(S.WORK) / 'sheet_job.json'; jp.write_text(json.dumps(dict(glb=str(glb), out_dir=str(out), hide=hide, shots=shots)))
with blender_lock():
    with (out / f'{clip}.log').open('w') as log:
        subprocess.run([S.BLENDER, '-b', '--factory-startup', '--python-exit-code', '1',
                        '--python', str(HERE / 'bl_clip_render.py'), '--', str(jp)],
                       stdout=log, stderr=subprocess.STDOUT,
                       env=blender_environment(S.WORK), check=True)
W, H = 420, 340; sheet = Image.new('RGB', (W * nf, H * len(views)), 'white')
for r_, v in enumerate(views):
    for i in range(nf): sheet.paste(Image.open(out / f'{clip}_{v}_{i}.png').convert('RGB'), (i * W, r_ * H))
p = out / f'sheet_{clip}.png'; sheet.resize((W * nf // 2, H * len(views) // 2)).save(p); print('wrote', p, list(map(int, fr)))
