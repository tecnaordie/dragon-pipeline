"""Run inside background Blender, after the standard exporter reimports the FBX."""
import bpy, sys, json, runpy
from pathlib import Path
runpy.run_path(str(Path(__file__).resolve().parents[1]/'dragonpipe'/'bl_fbx.py'),run_name='__main__')
path=Path(sys.argv[-1])
report=json.loads(path.read_text())
arm,=[o for o in bpy.context.scene.objects if o.type=='ARMATURE']
meshes=[m for m in bpy.context.scene.objects if m.type=='MESH']
assert all(any(mod.type=='ARMATURE' and mod.object==arm for mod in m.modifiers) for m in meshes)
report['bound_meshes']=len(meshes)
report['socket_bones']=[n for n in ('saddle_socket','seat','grip_L','grip_R','stirrup_L','stirrup_R') if n in arm.data.bones]
proxy=max(meshes,key=lambda m:len(m.data.polygons))
ad=arm.animation_data or arm.animation_data_create()
report['pose_checks']={}
for action in bpy.data.actions:
    ad.action=action
    if action.slots:ad.action_slot=action.slots[0]
    assert ad.action==action
    heights=[]
    start,end=action.frame_range
    for k in range(5):
        bpy.context.scene.frame_set(round(start+(end-start)*k/4))
        o=proxy.evaluated_get(bpy.context.evaluated_depsgraph_get())
        heights.append(round(min((o.matrix_world@v.co).z for v in o.data.vertices),5))
    report['pose_checks'][action.name]=heights
path.write_text(json.dumps(report,indent=2))
print('Checked proxy height and armature binding',flush=True)
