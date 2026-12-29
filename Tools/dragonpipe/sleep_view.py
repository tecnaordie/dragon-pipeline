"""Sleep pose from 3/4, side and top: DRAGONPIPE_SPECIES=dragon_j_adult py sleep_view.py <game.glb> <out.png>"""
import sys, json, subprocess, pathlib
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from glbskin import GlbRig
from run import blender_environment, blender_lock
import settings as S
from PIL import Image
TMP = pathlib.Path(__file__).resolve().parents[1]/'tmp'/'audit'; glb = pathlib.Path(sys.argv[1]).resolve(); name = glb.stem
G = GlbRig(glb); k = next(k for k in G.meshes if k.endswith('_Proxy'))
Q = G.pose('sleep', 1.0, only=lambda n: n == k)[k]
mid = ((Q.max(0) + Q.min(0)) / 2).tolist(); size = float((Q.max(0) - Q.min(0)).max())
shots = [dict(name=f'{name}_s{i}', clip='sleep', t=1.0, target=mid, dir=d, ortho=size * 1.15, res=[640, 480])
         for i, d in enumerate([[0.7, 0.45, 1], [1, 0.12, 0.02], [0.02, 1, 0.05]])]
h = next(i for i, n in enumerate(G.jnames) if n == 'head')
hm = G.world('sleep', 1.0)[G.joints[h]]; face = (hm[:3, 3]).tolist()
shots.append(dict(name=f'{name}_s3', clip='sleep', t=1.0, target=face, dir=[face[0] - mid[0], size * 0.2, face[2] - mid[2] + size * 0.15], ortho=size * 0.5, res=[640, 480]))
jp = TMP / f'{name}_sleep.json'
jp.write_text(json.dumps(dict(glb=str(glb), out_dir=str(TMP), hide=['LOD1', 'LOD2', 'LOD3'], shots=shots)))
with blender_lock(), (TMP / f'{name}_sleep.log').open('w') as log:
    subprocess.run([S.BLENDER, '-b', '--factory-startup', '--python-exit-code', '1', '--python', str(HERE / 'bl_clip_render.py'), '--', str(jp)],
                   stdout=log, stderr=subprocess.STDOUT, env=blender_environment(TMP), check=True)
sheet = Image.new('RGB', (2560, 480))
for i, s in enumerate(shots): sheet.paste(Image.open(TMP / f"{s['name']}.png").convert('RGB'), (i * 640, 0))
sheet.save(sys.argv[2]); print('wrote', sys.argv[2])
