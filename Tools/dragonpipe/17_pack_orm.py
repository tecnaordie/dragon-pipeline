"""Pack the baked AO / roughness / metallic maps into a glTF ORM texture (R = AO, G = roughness, B = metallic)
and report the value ranges of every baked map."""
import sys, numpy as np
from mh_common import *
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
L = WORK / 'lod'
ch = [np.asarray(Image.open(L / f'{SPECIES}_{k}.png').convert('L')) for k in ('ao', 'roughness', 'metallic')]
Image.fromarray(np.stack(ch, 2)).save(L / f'{SPECIES}_orm.png', optimize=True)
rep = {}
for k in ('basecolor', 'normal', 'roughness', 'metallic', 'ao', 'orm'):
    im = Image.open(L / f'{SPECIES}_{k}.png'); a = np.asarray(im.convert('RGB')).reshape(-1, 3)
    rep[k] = dict(size=im.size, mode=im.mode, mean=a.mean(0).round(1).tolist(), min=a.min(0).tolist(), max=a.max(0).tolist())
jdump(rep, QA / 'bake_maps.json'); print(rep)
