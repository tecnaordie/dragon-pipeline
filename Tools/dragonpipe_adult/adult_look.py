"""Defect sheet of finished adults: blink, roar, folded wing, sleep close-ups (what rigposes.py shows too small).
usage: py adult_look.py <tag> <species>[=glb] ... [--cells blinkL,roarF] [--mesh Proxy|LOD3|hero] -> tmp/adultlook/<species>_<tag>.jpg"""
import os, sys, json, copy, subprocess, pathlib
os.environ.setdefault('DRAGONPIPE_SPECIES', 'dragon_j_adult')
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path.insert(0, str(HERE.parent/'dragonpipe'))
from glbskin import GlbRig
from rigposes import Poser, quat, skin, unit
from mh_common import write, add_acc
OUT = pathlib.Path(__file__).resolve().parents[1]/'tmp'/'adultlook'; OUT.mkdir(parents=True, exist_ok=True)
WH = (480, 400)
# cell: (pose or clip, t, what to centre on, direction, ortho width as fraction of the body, head-relative direction)
CELLS = dict(blinkL=('blink', .18, 'eye_L', (.85, .1, .5), .11, 1), blinkR=('blink', .18, 'eye_R', (-.85, .1, .5), .11, 1), midL=('blink', .07, 'eye_L', (.85, .1, .5), .11, 1), openL=('blink', 0., 'eye_L', (.85, .1, .5), .11, 1), openR=('blink', 0., 'eye_R', (-.85, .1, .5), .11, 1),
    roarF=('roar', 1.2, 'jaw', (0, -.1, 1), .2, 1), roarL=('roar', 1.2, 'jaw', (1, 0, .35), .22, 1), roarR=('roar', 1.2, 'jaw', (-1, 0, .35), .22, 1), roarUp=('roar', 1.2, 'jaw', (.5, .45, 1), .2, 1),
    foldL=('folded', 0, None, (1, .15, .2), 0, 0), foldTop=('folded', 0, None, (0, 1, .02), 0, 0), foldBack=('folded', 0, None, (-.7, .5, -.8), 0, 0), foldR=('folded', 0, None, (-1, .3, .5), 0, 0),
    sleepL=('sleep', 1., None, (.8, .5, .8), 0, 0), sleepR=('sleep', 1., None, (-.8, .5, .6), 0, 0), sleepTop=('sleep', 1., None, (0, 1, .02), 0, 0), sleepHead=('sleep', 1., 'head', (.6, .5, 1), .3, 0),
    sleepBack=('sleep', 1., None, (.5, .5, -1), 0, 0), idle=('idle', 0., None, (.9, .25, .7), 0, 0), idleTop=('idle', 0., None, (0, 1, .02), 0, 0), idleBack=('idle', 0., None, (-.6, .4, -1), 0, 0), idleR=('idle', 0., None, (-1, .1, .05), 0, 0), sadL=('idle', 0., 'saddle_socket', (1, .12, .15), .5, 0), sadF=('idle', 0., 'saddle_socket', (.5, .5, .9), .5, 0), sadTop=('idle', 0., 'saddle_socket', (0, 1, .02), .5, 0), sadFly=('wing_flap_loop', 0., 'saddle_socket', (.8, .5, -.6), .5, 0), sadFly2=('wing_flap_loop', .4, 'saddle_socket', (.8, .3, .5), .5, 0),
    elL=('idle', 0., 'wing_forearm_L', (1, .3, .3), .45, 0), elR=('idle', 0., 'wing_forearm_R', (-1, .3, .3), .45, 0), elLu=('glide', 0., 'wing_forearm_L', (0, 1, .02), .6, 0), elRu=('glide', 0., 'wing_forearm_R', (0, 1, .02), .6, 0), elLd=('glide', 0., 'wing_forearm_L', (0, -1, .02), .6, 0), elRd=('glide', 0., 'wing_forearm_R', (0, -1, .02), .6, 0), mR=('roar', 1.2, 'jaw', (-.7, .05, .75), .11, 1), mL=('roar', 1.2, 'jaw', (.7, .05, .75), .11, 1), inL=('folded', 0., 'wing_forearm_L', (-.6, .5, .7), .5, 0), inR=('folded', 0., 'wing_forearm_R', (.6, .5, .7), .5, 0), fsL=('folded', 0., 'wing_forearm_L', (1, .1, 0), .6, 0), fsB=('folded', 0., 'wing_forearm_L', (.3, .3, -1), .6, 0),
    fzL=('folded', 0., 'wing_finger_3_02_L', (1, .1, 0), .28, 0), slL=('idle', 0., 'wing_forearm_L', (1, .1, .1), .25, 0),
    sl2L=('idle', 0., 'wing_finger_1_03_L', (1, .1, .1), .2, 0), sl2R=('idle', 0., 'wing_finger_1_03_R', (-1, .1, .1), .2, 0), sl2g=('open', 0., 'wing_finger_1_03_L', (0, -1, .1), .25, 0), sl2f=('glide', 0., 'wing_finger_1_03_L', (0, 1, .1), .2, 0),
    cnR=('roar', 1.2, 'lip_corner_R', (-.8, .0, .6), .07, 1), cnL=('roar', 1.2, 'lip_corner_L', (.8, .0, .6), .07, 1), cnRf=('roar', 1.2, 'lip_corner_R', (-.2, .0, 1), .07, 1),
    shR=('idle', 0., 'wing_upperarm_R', (-1, .35, .7), .35, 0), shRs=('sleep', 1., 'wing_upperarm_R', (-1, .5, .7), .4, 0), shRr=('roar', 1.2, 'wing_upperarm_R', (-1, .35, .7), .35, 0), shRt=('sleep', 1., 'wing_upperarm_R', (-.2, 1, .3), .4, 0),
    idleHead=('idle', 0., 'head', (.8, .1, .8), .3, 0))
BASE = 'blinkL,blinkR,midL,openL,roarF,roarL,roarR,roarUp,foldL,foldTop,foldBack,foldR,sleepL,sleepR,sleepTop,sleepHead'


def jobs(path, name, cells, mesh, zoom=1.):
    G = GlbRig(path); P = Poser(G); g = copy.deepcopy(G.g); data = bytearray(G.b)
    key = next((k for k in G.meshes if k.endswith('_'+mesh)), None) or max(G.meshes, key=lambda k: len(G.meshes[k]['P'])); m = G.meshes[key]; m.setdefault('W', 0)
    if len(m['P']) > 200000: s = slice(None, None, 20); m = {k: (v[s] if k in 'PJW' else v) for k, v in m.items()}
    W = P.poses()['folded']; t = add_acc(g, data, np.zeros((1, 1), np.float32), 5126, 'SCALAR', True); ch, sm = [], []
    for i, j in enumerate(G.joints):
        L = (np.linalg.inv(W[P.par[i]]) if P.par[i] >= 0 else np.eye(4)) @ W[i]
        for pa, v, ty in (('rotation', quat(L[:3, :3]), 'VEC4'), ('translation', L[:3, 3], 'VEC3')):
            ch.append(dict(sampler=len(sm), target=dict(node=j, path=pa))); sm.append(dict(input=t, output=add_acc(g, data, np.array([v], np.float32), 5126, ty), interpolation='LINEAR'))
    g['animations'].append(dict(name='folded', channels=ch, samplers=sm)); tmp = OUT/f'{name}.glb'; write(tmp, g, data)
    root = G.parent.get(G.joints[0]); off = G.world()[root][:3, 3] if root is not None else np.zeros(3); size = float(np.ptp(m['P'], axis=0).max()); shots = []
    for c in cells:
        clip, tt, bone, d, o, rel = CELLS[c]; M = W if clip == 'folded' else P.clip(clip, tt); d = np.array(d, float)
        if bone:
            i = P.ix[bone]; tgt = M[i, :3, 3].copy(); A = M[P.ix['head'], :3, :3] @ P.rest[P.ix['head'], :3, :3].T
            if rel: d = A @ d
            if bone == 'jaw': tgt += A @ np.array([0, -.005, .055])*size
            if bone == 'head': tgt += A @ np.array([0, 0, .04])*size
            o = o*size*zoom
        else:
            Q = skin(m, M @ G.ibm); u_ = unit(d); r = unit(np.cross((0, 1, 0), u_)); u = np.cross(u_, r); a, b = Q @ r, Q @ u
            o = max(np.ptp(a), np.ptp(b)*WH[0]/WH[1])*1.03; tgt = r*(a.max()+a.min())/2 + u*(b.max()+b.min())/2 + u_*(Q @ u_).mean()
        shots.append(dict(name=f'{name}_{c}', clip=clip, t=tt, target=(tgt+off).tolist(), dir=unit(d).tolist(), ortho=float(o), res=list(WH)))
    hide = [] if mesh == 'hero' else [k for k in ('Proxy', 'LOD1', 'LOD2', 'LOD3') if k != mesh]
    jp = OUT/f'{name}.json'; jp.write_text(json.dumps(dict(glb=str(tmp), out_dir=str(OUT), hide=hide, shots=shots))); return jp, tmp, shots


def look(tag, items, cells, mesh='Proxy', zoom=1., cols=4):
    from run import blender_environment, blender_lock
    import settings as S
    from PIL import Image, ImageDraw
    todo = [(f'{sp}_{tag}', *jobs(p, f'{sp}_{tag}', cells, mesh, zoom)) for sp, p in items]
    with blender_lock():
        for name, jp, tmp, shots in todo:
            with (OUT/f'{name}.log').open('w') as log:
                r = subprocess.run([S.BLENDER, '-b', '--factory-startup', '--python-exit-code', '1', '--python', str(HERE.parent/'dragonpipe/bl_clip_render.py'), '--', str(jp)], stdout=log, stderr=subprocess.STDOUT, env=blender_environment(OUT))
            tmp.unlink(); print(name, r.returncode, flush=True)
    for name, jp, tmp, shots in todo:
        rows = -(-len(shots)//cols); sheet = Image.new('RGB', (WH[0]*cols, WH[1]*rows))
        for i, s in enumerate(shots):
            f = OUT/f"{s['name']}.png"; im = Image.open(f).convert('RGB'); ImageDraw.Draw(im).text((5, 5), s['name'], fill=(255, 60, 60)); sheet.paste(im, (i % cols*WH[0], i//cols*WH[1])); f.unlink()
        sheet.save(OUT/f'{name}.jpg', quality=90)


if __name__ == '__main__':
    a = sys.argv[1:]; o = {}
    while any(x.startswith('--') for x in a): i = next(i for i, x in enumerate(a) if x.startswith('--')); o[a[i][2:]] = a[i+1]; del a[i:i+2]
    items = [(x.split('=')[0], x.split('=')[1] if '=' in x else ROOT/f"work/{x}/final_v2/{x}_{'hero_rigged' if o.get('mesh') == 'hero' else 'game'}.glb") for x in a[1:]]
    look(a[0], items, o.get('cells', BASE).split(','), o.get('mesh', 'Proxy'), float(o.get('zoom', 1)), int(o.get('cols', 4)))







