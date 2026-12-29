"""Blender (background): proxy (<=80k) + LOD1/2/3 from the hero, one atlas UV (Smart UV, non-overlapping),
4096 bakes from the hero: base color, tangent normal, roughness, metallic, AO (+ packed ORM).
usage: blender -b --factory-startup --python bl_lod_bake.py -- <hero.glb> <out_dir> [bake_res]"""
import bpy, sys, json, os, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from settings import NAME, SPECIES
argv = sys.argv[sys.argv.index('--') + 1:]
HERO, OUT = argv[0], argv[1]; RES = int(argv[2]) if len(argv) > 2 else 4096
os.makedirs(OUT, exist_ok=True); bpy.context.preferences.filepaths.temporary_directory = OUT
t0 = time.time()
def log(*a): print('[lod]', f'{time.time()-t0:.0f}s', *a, flush=True)
TARGET = {'proxy': 78000, 'lod1': 40000, 'lod2': 15000, 'lod3': 5000}

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=HERO)
for o in list(bpy.context.scene.objects):       # the glTF importer adds an 'Icosphere' MESH as bone custom shape: it must not become a part
    if o.type == 'ARMATURE':
        for pb in o.pose.bones: pb.custom_shape = None
for o in list(bpy.context.scene.objects):
    if o.type == 'MESH' and o.name.startswith('Icosphere'): bpy.data.objects.remove(o, do_unlink=True)
high = [o for o in bpy.context.scene.objects if o.type == 'MESH']
for o in high:                                   # apply node transforms (eyeballs carry a translation)
    o.select_set(True)
bpy.context.view_layer.objects.active = high[0]
bpy.ops.object.parent_clear(type='CLEAR_KEEP_TRANSFORM'); bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
for o in list(bpy.context.scene.objects):
    if o.type != 'MESH': bpy.data.objects.remove(o, do_unlink=True)
names = sorted(o.name for o in high); PART = {n: i for i, n in enumerate(names)}
json.dump(PART, open(os.path.join(OUT, 'part_ids.json'), 'w'), indent=1)
ntri = lambda o: sum(len(p.vertices) - 2 for p in o.data.polygons)
total_parts = sum(ntri(o) for o in high if o.name != f'{NAME}_Body'); body_t = ntri(bpy.data.objects[f'{NAME}_Body'])
log('hero tris body', body_t, 'parts', total_parts)

# ---------------- low copies, per-part decimation, join
lows = []
for o in high:
    c = o.copy(); c.data = o.data.copy(); c.name = o.name + '_low'; bpy.context.scene.collection.objects.link(c)
    a = c.data.attributes.new('_PART', 'FLOAT', 'POINT'); a.data.foreach_set('value', [float(PART[o.name])] * len(c.data.vertices))
    bpy.ops.object.select_all(action='DESELECT'); c.select_set(True); bpy.context.view_layer.objects.active = c
    if o.name == f'{NAME}_Body':
        bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.mesh.remove_doubles(threshold=1e-6); bpy.ops.object.mode_set(mode='OBJECT')
        ratio = (TARGET['proxy'] - 7000) / ntri(c)
    else:
        ratio = max(0.06, min(1.0, 60 / max(ntri(c), 1))) if ntri(c) < 1500 else 0.06
    m = c.modifiers.new('dec', 'DECIMATE'); m.ratio = ratio; m.use_collapse_triangulate = True
    bpy.ops.object.modifier_apply(modifier='dec'); lows.append(c)
    log('decimated', o.name, ntri(c))
bpy.ops.object.select_all(action='DESELECT')
for c in lows: c.select_set(True)
bpy.context.view_layer.objects.active = lows[0]; bpy.ops.object.join(); proxy = bpy.context.view_layer.objects.active; proxy.name = f'{NAME}_Proxy'
bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.mesh.quads_convert_to_tris(); bpy.ops.object.mode_set(mode='OBJECT')
for uv in list(proxy.data.uv_layers): proxy.data.uv_layers.remove(uv)
for ca in list(proxy.data.color_attributes): proxy.data.color_attributes.remove(ca)
proxy.data.materials.clear()
uvl = proxy.data.uv_layers.new(name='UVMap'); proxy.data.uv_layers.active = uvl
bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.uv.smart_project(angle_limit=float(os.environ.get('UV_ANGLE', '1.15')), island_margin=0.004, area_weight=0.0, correct_aspect=True, scale_to_bounds=False)
bpy.ops.uv.pack_islands(rotate=True, margin=0.004)
bpy.ops.object.mode_set(mode='OBJECT')
log('proxy tris', ntri(proxy))

# ---------------- bake setup
sc = bpy.context.scene; sc.render.engine = 'CYCLES'
prefs = bpy.context.preferences.addons['cycles'].preferences
for dev in ('OPTIX', 'CUDA'):
    try:
        prefs.compute_device_type = dev; prefs.get_devices()
        if any(d.type == dev for d in prefs.devices): break
    except Exception: pass
for d in prefs.devices: d.use = (d.type != 'CPU')
for im in bpy.data.images:                       # 8192 sources do not fit the GPU with the hero mesh: bake from 4096 copies
    if im.size[0] > 4096: im.scale(4096, 4096)
sc.cycles.device = 'GPU'; sc.cycles.samples = 16; sc.cycles.use_denoising = False
log('device', prefs.compute_device_type, [d.name for d in prefs.devices if d.use])
mat = bpy.data.materials.new(f'M_{NAME}'); mat.use_nodes = True; proxy.data.materials.append(mat)
nt = mat.node_tree; img_node = nt.nodes.new('ShaderNodeTexImage'); nt.nodes.active = img_node
def new_img(name, non_color=False, float_=False):
    im = bpy.data.images.new(name, RES, RES, alpha=False, float_buffer=float_)
    if non_color: im.colorspace_settings.name = 'Non-Color'
    return im
bk = sc.render.bake; bk.use_selected_to_active = True; bk.cage_extrusion = 0.006; bk.max_ray_distance = 0.03; bk.margin = 16; bk.margin_type = 'EXTEND'
bpy.ops.object.select_all(action='DESELECT')
for o in high: o.select_set(True)
proxy.select_set(True); bpy.context.view_layer.objects.active = proxy

def bake(kind, fname, non_color, **kw):
    im = new_img(fname, non_color, float_=(kind == 'NORMAL')); img_node.image = im
    tt = time.time(); bpy.ops.object.bake(type=kind, **kw)
    im.filepath_raw = os.path.join(OUT, fname + '.png'); im.file_format = 'PNG'
    if kind == 'NORMAL': sc.render.image_settings.color_depth = '16'
    im.save(); log('baked', fname, f'{time.time()-tt:.0f}s'); return im

bake('DIFFUSE', f'{SPECIES}_basecolor', False, pass_filter={'COLOR'})
bake('NORMAL', f'{SPECIES}_normal', True, normal_space='TANGENT')
bake('ROUGHNESS', f'{SPECIES}_roughness', True)
# metallic: route each high material's Metallic input into an emission shader, bake EMIT
saved = []
for o in high:
    for m in o.data.materials:
        if m is None or not m.use_nodes or any(s[0] == m for s in saved): continue
        t = m.node_tree; bs = next((n for n in t.nodes if n.type == 'BSDF_PRINCIPLED'), None); outn = next((n for n in t.nodes if n.type == 'OUTPUT_MATERIAL'), None)
        if bs is None or outn is None: continue
        em = t.nodes.new('ShaderNodeEmission'); mi = bs.inputs['Metallic']
        if mi.is_linked: t.links.new(mi.links[0].from_socket, em.inputs['Color'])
        else: v = mi.default_value; em.inputs['Color'].default_value = (v, v, v, 1)
        old = outn.inputs['Surface'].links[0].from_socket if outn.inputs['Surface'].is_linked else None
        t.links.new(em.outputs['Emission'], outn.inputs['Surface']); saved.append((m, old, em, outn))
bake('EMIT', f'{SPECIES}_metallic', True)
for m, old, em, outn in saved:
    if old: m.node_tree.links.new(old, outn.inputs['Surface'])
    m.node_tree.nodes.remove(em)
sc.cycles.samples = 32
bake('AO', f'{SPECIES}_ao', True)

# ---------------- LODs from the proxy (UVs survive collapse decimation, so all LODs share the atlas)
def export(o, path):
    bpy.ops.object.select_all(action='DESELECT'); o.select_set(True); bpy.context.view_layer.objects.active = o
    bpy.ops.export_scene.gltf(filepath=path, use_selection=True, export_format='GLB', export_materials='NONE', export_attributes=True,
                              export_yup=True, export_apply=True, export_normals=True, export_texcoords=True)
export(proxy, os.path.join(OUT, 'mesh_proxy.glb'))
counts = {'proxy': ntri(proxy)}
for k in ('lod1', 'lod2', 'lod3'):
    c = proxy.copy(); c.data = proxy.data.copy(); c.name = f'{NAME}_' + k.upper(); sc.collection.objects.link(c)
    m = c.modifiers.new('dec', 'DECIMATE'); m.ratio = TARGET[k] / ntri(proxy); m.use_collapse_triangulate = True
    bpy.ops.object.select_all(action='DESELECT'); c.select_set(True); bpy.context.view_layer.objects.active = c
    bpy.ops.object.modifier_apply(modifier='dec'); counts[k] = ntri(c); export(c, os.path.join(OUT, f'mesh_{k}.glb')); log(k, counts[k])
json.dump(counts, open(os.path.join(OUT, 'lod_counts.json'), 'w'))
log('done', counts)
