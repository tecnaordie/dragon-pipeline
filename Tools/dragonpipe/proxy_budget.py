"""Bring the Proxy (LOD0) of a finished game GLB under the 80k budget with the multi-pose collapse of lod_rebuild.py. Works on the finished Proxy, not on
the hero: the hero does not carry the later eye, lid, mouth and shoulder fixes. Every kept vertex is an old one (place, bones, weights); LOD1-3, textures, clips stay.
usage: py proxy_budget.py <in.glb> <out.glb> [79500]"""
import os, sys
os.environ.setdefault('DRAGONPIPE_SPECIES', 'dragon_j_adult')
import numpy as np
import cells
from gfix import Edit
from soft import View, skin
from lod_rebuild import rebuild, unblack, POSES, EYE_W


def main(src, dst, target='79500'):
    E = Edit(src); V = View(src); m = E.mesh[E.px]; T = int(target); X = np.stack([m['P'] if c == 'rest@0' else skin(m, V.bones(c.split('@')[0], float(c.split('@')[1])) @ E.G.ibm) for c in POSES])
    face = np.isin(m['J'], [i for i, j in enumerate(E.G.jnames) if j.startswith(('eye', 'jaw', 'lip', 'tongue', 'teeth', 'tooth'))]); a = (m['W']*face).sum(1); eye = np.isin(E.dom(m), [E.ix['eye_L'], E.ix['eye_R']])
    see = np.zeros(len(eye), bool); see[m['F'][np.unique(np.concatenate([V.ids(m, c)[0] for c in cells.FACE+cells.TWIN]))].ravel()] = True
    w = 1+19*np.clip(a, 0, 1); w[eye] = np.where(see[eye], EYE_W['LOD1'], .05); new = rebuild(m, X, w, T, E.size); new['node'] = m['node']; E.mesh[E.px] = new; unblack(E, (E.px,)) if len(new['F']) < len(m['F']) else None
    print(E.px, len(m['F']), '->', len(new['F']), 'triangles', len(m['P']), '->', len(new['P']), 'vertices', flush=True); assert len(new['F']) <= 80000
    for k in [k for k in E.mesh if k != E.px]: del E.mesh[k]
    E.save(dst)


if __name__ == '__main__': main(*sys.argv[1:])
