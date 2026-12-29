"""Texture repair in and around a sculpted mouth (dragon_c_adult): pale or skin-coloured texels that bleed over the island borders of gum, palate and tongue
take the nearest gum texel, and gum colour that ran onto the snout tip becomes skin again. Changes the base colour map only, so it works for every LOD.
usage: py mouth_specks.py <in.glb> <out.glb> [red=.6] [snout=1]"""
import os, sys
os.environ.setdefault('DRAGONPIPE_SPECIES', 'dragon_j_adult')
import numpy as np
from gfix import *
from soft import View
from tooth_clean import find


def mask(S, U, F, grow=0):
    im = Image.new('L', (S, S)); d = ImageDraw.Draw(im)
    for q in F: d.polygon([tuple(x) for x in U[q]*S-.5], fill=1, outline=1)
    M = np.asarray(im) > 0; return ndi.binary_dilation(M, iterations=grow) if grow else M


def main(src, dst, red=.6, snout=1):
    E = Edit(src); V = View(src); m = E.mesh[E.px]; T = E.maps['basecolor']; S = len(T); F = m['F']; w, near, inn, t, _ = find(E, .008, red); gum = inn & ~t; skin = np.isin(w[F], w[F[~inn & near]]).any(1); tooth = np.isin(w[F], w[F[t]]).any(1); deep = gum & ~skin & ~tooth
    M = mask(S, m['uv'], F[deep], 4) & ~mask(S, m['uv'], F[~deep]); c = T[..., :3].astype(int); bad = M & ((c[..., 0] < 1.45*c[..., 1]) | (c[..., 1] > 118)); i = ndi.distance_transform_edt(~(M & ~bad), return_distances=False, return_indices=True); T[bad] = T[i[0][bad], i[1][bad]]; print('gum texels', int(M.sum()), 'repaired', int(bad.sum()))
    if snout:
        jaw = np.array([n.startswith(('jaw', 'lip_lower', 'tongue')) for n in E.G.jnames]); up = (m['W']*jaw[m['J']]).sum(1)[F].max(1) < .3; seen = np.zeros(len(F), bool); seen[np.unique(np.concatenate([V.ids(m, f'idle:jaw+0/0/.05:{d}:.16:rel')[0] for d in ('0/.35/1', '.5/.35/1', '-.5/.35/1', '0/0/1', '0/-.25/1')]))] = True
        n = np.cross(m['P'][F[:, 1]]-m['P'][F[:, 0]], m['P'][F[:, 2]]-m['P'][F[:, 0]]); n /= np.linalg.norm(n, axis=1)[:, None]+1e-12; z = m['P'][F].mean(1)[:, 2]; f = seen & up & ~t & near & (n[:, 2] > .15) & (z > np.quantile(z[near & up], .8)); M = mask(S, m['uv'], F[f], 2); c = T[..., :3].astype(int); bad = M & (c[..., 0] > 1.12*c[..., 1]); bad = ndi.binary_dilation(bad, iterations=1) & M; good = np.argwhere(M & ~bad)
        lab, k = ndi.label(bad); i = ndi.distance_transform_edt(bad, return_distances=False, return_indices=True); q = np.argwhere(bad); R = np.random.default_rng(2); g = good[R.integers(len(good), size=len(q))]; T[q[:, 0], q[:, 1]] = (.65*T[i[0][bad], i[1][bad]]+.35*T[g[:, 0], g[:, 1]]).astype(np.uint8); print('snout faces', int(f.sum()), 'texels', int(M.sum()), 'back to skin', len(q))
    E.save(dst)


if __name__ == '__main__': main(sys.argv[1], sys.argv[2], **{k: float(v) for k, v in (a.split('=') for a in sys.argv[3:])})
