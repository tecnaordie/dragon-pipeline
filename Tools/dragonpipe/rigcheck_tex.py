"""Extract the atlas PNGs of game GLBs for Scripts/rigcheck_import.py. usage: DRAGONPIPE_SPECIES=dragon_j_adult py rigcheck_tex.py <model>..."""
import sys, pathlib
import settings as S
from mh_common import read
out = S.PROJECT/'qa/rigcheck_tex'; out.mkdir(exist_ok=True)
for m in sys.argv[1:]:
    g, b = read(str(next(f for f in (S.PROJECT/f'work/{m}/{v}/{m}_game.glb' for v in ('final_v4', 'final_v3', 'final_v2')) if f.exists()))); mat = g['materials'][g['meshes'][0]['primitives'][0]['material']]; pbr = mat['pbrMetallicRoughness']
    for k, t in (('BC', pbr['baseColorTexture']), ('ORM', pbr['metallicRoughnessTexture']), ('N', mat['normalTexture'])):
        v = g['bufferViews'][g['images'][g['textures'][t['index']]['source']]['bufferView']]; o = v.get('byteOffset', 0); (out/f'{m}_{k}.png').write_bytes(bytes(b[o:o+v['byteLength']]))
    print(m, 'materials', len(g['materials']))
