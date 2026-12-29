"""Blender: orthographic/perspective review renders of a GLB.
usage: blender -b --factory-startup --python bl_render.py -- job.json
job = {glb, out_dir, engine: WORKBENCH|EEVEE, views: [{name, target:[x,y,z] (glTF coords), dir:[dx,dy,dz] view direction
       from target to camera (glTF coords), ortho: width_m | null, lens, res:[w,h]}], flat: bool}"""
import bpy, sys, json, math
from mathutils import Vector
job = json.load(open(sys.argv[sys.argv.index('--') + 1]))
bpy.ops.wm.read_factory_settings(use_empty=True)
def load(glbs):
    for o in list(bpy.data.objects):
        if o.type != 'CAMERA' and o.type != 'LIGHT': bpy.data.objects.remove(o, do_unlink=True)
    for m in list(bpy.data.meshes): bpy.data.meshes.remove(m)
    for m in list(bpy.data.materials): bpy.data.materials.remove(m)
    for im in list(bpy.data.images): bpy.data.images.remove(im)
    for glb in (glbs if isinstance(glbs, list) else [glbs]):
        bpy.ops.import_scene.gltf(filepath=glb)
batches = job.get('batches') or [dict(glb=job['glb'], views=job['views'])]
load(batches[0]['glb'])
sc = bpy.context.scene
gl = lambda v: Vector((v[0], -v[2], v[1]))        # glTF -> Blender
eng = job.get('engine', 'WORKBENCH')
sc.render.engine = 'BLENDER_EEVEE' if eng == 'EEVEE' else 'BLENDER_WORKBENCH'
if eng == 'WORKBENCH':
    sh = sc.display.shading; sh.light = 'FLAT' if job.get('flat') else 'STUDIO'; sh.color_type = job.get('color', 'TEXTURE')
    sh.show_cavity = False
else:
    w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True
    w.node_tree.nodes['Background'].inputs[0].default_value = (0.9, 0.9, 0.92, 1); w.node_tree.nodes['Background'].inputs[1].default_value = 0.9
    for d, e in (((-0.5, -0.8, 1.0), 3.0), ((0.8, 0.6, 0.5), 1.2), ((0, 1, 0.2), 1.0)):
        L = bpy.data.lights.new('sun', 'SUN'); L.energy = e; o = bpy.data.objects.new('sun', L); sc.collection.objects.link(o)
        o.rotation_euler = Vector(d).to_track_quat('Z', 'Y').to_euler()
sc.view_settings.view_transform = 'Standard'
sc.render.film_transparent = False
cam = bpy.data.cameras.new('cam'); co = bpy.data.objects.new('cam', cam); sc.collection.objects.link(co); sc.camera = co
for bi, batch in enumerate(batches):
  if bi: load(batch['glb'])
  for v in batch['views']:
      t = gl(v['target']); d = gl(v['dir']).normalized()
      co.location = t + d * v.get('dist', 6.0)
      co.rotation_euler = (-d).to_track_quat('-Z', 'Y').to_euler()
      if v.get('ortho'):
          cam.type = 'ORTHO'; cam.ortho_scale = v['ortho']
      else:
          cam.type = 'PERSP'; cam.lens = v.get('lens', 50)
      cam.clip_end = 100
      sc.render.resolution_x, sc.render.resolution_y = v.get('res', [1024, 1024])
      sc.render.filepath = job['out_dir'] + '/' + v['name'] + '.png'
      bpy.ops.render.render(write_still=True)
      print('wrote', sc.render.filepath, flush=True)
