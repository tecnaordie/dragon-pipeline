"""Blender (background): render views of a rigged GLB at given clip times (what a viewer shows).
usage: blender -b --factory-startup --python bl_clip_render.py -- job.json
job = {glb, out_dir, hide: [substr...], shots: [{name, clip, t (s), target:[x,y,z] glTF-asset coords (root at origin),
       dir:[dx,dy,dz] (from target to camera), ortho: width_m, res:[w,h]}]}
Shots sharing a clip reuse the action; frames come from t*30 (the clips are 30 fps)."""
import bpy, sys, json, math
from mathutils import Vector
job = json.load(open(sys.argv[sys.argv.index('--') + 1]))
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene; sc.render.fps = 30
bpy.ops.import_scene.gltf(filepath=job['glb'], import_pack_images=True)
for o in sc.objects:
    if o.type == 'MESH' and any(h in o.name for h in job.get('hide', [])): o.hide_render = True; o.hide_viewport = True
arm = next((o for o in sc.objects if o.type == 'ARMATURE'), None)
sc.render.engine = 'BLENDER_WORKBENCH'
sh = sc.display.shading; sh.light = 'STUDIO'; sh.color_type = 'TEXTURE'; sh.show_cavity = False
sc.view_settings.view_transform = 'Standard'
cam = bpy.data.cameras.new('cam'); co = bpy.data.objects.new('cam', cam); sc.collection.objects.link(co); sc.camera = co
gl = lambda v: Vector((v[0], -v[2], v[1]))
acts = {a.name: a for a in bpy.data.actions}
def use(clip):
    a = next(a for n, a in acts.items() if n == clip or n.startswith(clip))
    ad = arm.animation_data or arm.animation_data_create(); ad.action = a
    try:
        if a.slots: ad.action_slot = a.slots[0]
    except Exception: pass
last_glb = job['glb']
for s in job['shots']:
    if s.get('glb') and s['glb'] != last_glb:       # static (pre-posed) GLB for this shot: reload the scene
        for o in list(bpy.data.objects):
            if o.type not in ('CAMERA', 'LIGHT'): bpy.data.objects.remove(o, do_unlink=True)
        for m in list(bpy.data.meshes): bpy.data.meshes.remove(m)
        bpy.ops.import_scene.gltf(filepath=s['glb'], import_pack_images=True); last_glb = s['glb']
        for o in sc.objects:
            if o.type == 'MESH' and any(h in o.name for h in job.get('hide', [])): o.hide_render = True
    if s.get('clip'):
        use(s['clip']); f = s['t'] * 30.0
        sc.frame_set(int(math.floor(f)), subframe=f - math.floor(f)); bpy.context.view_layer.update()
    t = gl(s['target']); d = gl(s['dir']).normalized()
    co.location = t + d * s.get('dist', 3.0); co.rotation_euler = (-d).to_track_quat('-Z', 'Y').to_euler()
    cam.type = 'ORTHO'; cam.ortho_scale = s.get('ortho', 0.4); cam.clip_end = 50; cam.clip_start = 0.01
    sc.render.resolution_x, sc.render.resolution_y = s.get('res', [512, 512])
    sc.render.filepath = job['out_dir'] + '/' + s['name'] + '.png'
    bpy.ops.render.render(write_still=True); print('wrote', sc.render.filepath, flush=True)
