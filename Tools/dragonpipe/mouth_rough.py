"""Wet white glare in the mouth: tongue, gums and throat get a roughness of at least `lo`. Only the G channel of the orm map changes.
usage: py mouth_rough.py <in.glb> <out.glb> [lo=.55]      mouth = faces of tongue bones, and red or pink faces of head and jaw"""
import sys, numpy as np
from PIL import Image, ImageDraw
from gfix import Edit


def main(src, dst, lo='.55'):
    E = Edit(src); m = E.mesh[E.px]; J = np.array(E.G.jnames); d = J[E.dom(m)][m['F'][:, 0]]; S = E.maps['orm'].shape[0]; B = E.maps['basecolor']; c = (m['uv'][m['F']].mean(1)*B.shape[0]).astype(int).clip(0, B.shape[0]-1); r, g, b = B[c[:, 1], c[:, 0], :3].T.astype(float)
    t = np.char.startswith(d, 'tongue'); med = np.median(np.c_[r, g, b][t], 0) if t.any() else np.array([190, 70, 80.]); near = np.linalg.norm(np.c_[r, g, b]-med, axis=1) < 45; y = m['P'][m['F']].mean(1); jaw = E.H[E.ix['jaw']]; hd = np.char.startswith(d, 'jaw') | np.char.startswith(d, 'head') | np.char.startswith(d, 'lip'); size = np.linalg.norm(E.H[E.ix['head']]-jaw)
    near &= hd & (np.abs(y[:, 0]) < .8*np.abs(E.H[E.ix['eye_L'], 0]) if 'eye_L' in E.ix else True); f = t | near; im = Image.new('L', (S, S)); dr = ImageDraw.Draw(im)
    for q in (m['uv']*S)[m['F'][f]]: dr.polygon([tuple(x) for x in q], fill=1, outline=1)
    k = np.asarray(im) > 0; G = E.maps['orm'][..., 1]; o = G[k].copy(); G[k] = np.maximum(G[k], int(float(lo)*255)); E.save(dst); print(src.split('/')[-1], 'mouth faces', int(t.sum()), int(near.sum()), 'roughness 5 % / median before', np.percentile(o, [5, 50]).round() if len(o) else None)


if __name__ == '__main__': main(*sys.argv[1:3], **dict(a.split('=') for a in sys.argv[3:]))
