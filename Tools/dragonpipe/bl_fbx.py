"""Blender (background): game glTF -> FBX (proxy + LODs, skeleton, all clips), then re-import the FBX and report.
usage: blender -b --factory-startup --python bl_fbx.py -- <game.glb> <out.fbx> <report.json> [preview_dir]"""
import bpy, sys, json, os, math
argv = sys.argv[sys.argv.index('--') + 1:]
GLB, FBX, REP = argv[:3]; PREV = argv[3] if len(argv) > 3 else None
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.scene.render.fps = 30
bpy.ops.import_scene.gltf(filepath=GLB, bone_heuristic='TEMPERANCE', import_pack_images=True)
arm = next(o for o in bpy.context.scene.objects if o.type == 'ARMATURE')
acts = sorted(a.name for a in bpy.data.actions)
print('[fbx] imported actions', acts, flush=True)


def set_action(a):
    ad = arm.animation_data or arm.animation_data_create(); ad.action = a
    try:
        if a.slots: ad.action_slot = a.slots[0]
    except Exception: pass
    fr = a.frame_range; bpy.context.scene.frame_start, bpy.context.scene.frame_end = int(fr[0]), int(fr[1])


# ---------------- preview frames of each clip on the proxy (LODs hidden)
if PREV:
    os.makedirs(PREV, exist_ok=True); sc = bpy.context.scene; sc.render.engine = 'BLENDER_EEVEE_NEXT' if 'BLENDER_EEVEE_NEXT' in [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties['engine'].enum_items] else 'BLENDER_EEVEE'
    for o in sc.objects:
        if o.type == 'MESH' and 'LOD' in o.name: o.hide_render = True
    w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (0.85, 0.86, 0.9, 1)
    L = bpy.data.lights.new('sun', 'SUN'); L.energy = 3; lo = bpy.data.objects.new('sun', L); sc.collection.objects.link(lo); lo.rotation_euler = (0.8, 0.2, 0.6)
    cam = bpy.data.cameras.new('cam'); cam.type = 'ORTHO'; cam.ortho_scale = 2.6; co = bpy.data.objects.new('cam', cam); sc.collection.objects.link(co); sc.camera = co
    co.location = (3.2, -4.2, 2.0); co.rotation_euler = (math.radians(75), 0, math.radians(37))
    sc.render.resolution_x = sc.render.resolution_y = 360
    for a in bpy.data.actions:
        set_action(a); f0, f1 = sc.frame_start, sc.frame_end
        for j, f in enumerate([f0 + (f1 - f0) * k // 4 for k in range(4)]):
            sc.frame_set(f); sc.render.filepath = os.path.join(PREV, f'{a.name}_{j}.png'); bpy.ops.render.render(write_still=True)
    print('[fbx] previews done', flush=True)

# ---------------- FBX export
arm.animation_data.action = None
bpy.ops.object.select_all(action='SELECT')
bpy.ops.export_scene.fbx(filepath=FBX, use_selection=False, object_types={'ARMATURE', 'MESH'}, add_leaf_bones=False, bake_anim=True,
                         bake_anim_use_all_actions=True, bake_anim_use_nla_strips=False, bake_anim_force_startend_keying=True,
                         bake_anim_simplify_factor=0.0, path_mode='COPY', embed_textures=True, mesh_smooth_type='FACE',
                         primary_bone_axis='Y', secondary_bone_axis='X', apply_unit_scale=True, use_armature_deform_only=False)
print('[fbx] exported', FBX, flush=True)

# ---------------- verify: re-import the FBX
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=FBX)
arms = [o for o in bpy.context.scene.objects if o.type == 'ARMATURE']; meshes = [o for o in bpy.context.scene.objects if o.type == 'MESH']
rep = dict(armatures=len(arms), bones=len(arms[0].data.bones) if arms else 0,
           meshes={m.name: dict(tris=sum(len(p.vertices) - 2 for p in m.data.polygons), vertex_groups=len(m.vertex_groups),
                                materials=[s.material.name for s in m.material_slots if s.material]) for m in meshes},
           actions={a.name: [round(a.frame_range[0]), round(a.frame_range[1])] for a in bpy.data.actions},
           images=[i.name for i in bpy.data.images], fps=bpy.context.scene.render.fps)
json.dump(rep, open(REP, 'w'), indent=1); print('[fbx] verify', json.dumps(rep)[:1500], flush=True)
