"""Serialize Blender access and keep its scratch directories on D:."""
from adult import *
import subprocess, time

def export():
    lock=base.PROJECT/'.blender.lock'
    tmp=(HERE/'blender_tmp')
    tmp.mkdir(exist_ok=True,parents=True)
    owned_lock=False
    while True:
        if os.environ.get('DRAGONPIPE_LOCK_HELD')=='1':
            break
        if lock.exists():
            try:
                holder=lock.read_text(encoding='utf8',errors='ignore')
            except OSError:
                holder=''
            if species in holder:
                break
        try:
            if not lock.exists():
                with lock.open('x',encoding='ascii') as f:f.write('dragonpipe')
                owned_lock=True
                break
        except FileExistsError:
            pass
        print('Waiting for Blender lock',flush=True)
        time.sleep(20)
    try:
        if subprocess.run(['tasklist','/FI','IMAGENAME eq blender.exe','/FO','CSV'],
                          capture_output=True).stdout.lower().find(b'blender.exe')>=0:
            raise RuntimeError('Another Blender process is running')
        env=dict(os.environ,TEMP=str(tmp),TMP=str(tmp),BLENDER_USER_RESOURCES=str(tmp/'user'),
                 PYTHONDONTWRITEBYTECODE='1')
        report=qa/'fbx_report.json'
        argv=[base.BLENDER,'-b','--factory-startup','--python-exit-code','1','--python',str(HERE/'roundtrip.py'),'--',
              str(out/f'{species}_game.glb'),str(out/f'{species}_game.fbx'),str(report)]
        with (HERE/'fbx.log').open('w') as log:
            subprocess.run(argv,cwd=HERE,stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
        info=json.loads(report.read_text())
        assert info['armatures']==1 and info['bones']==nb and len(info['meshes'])==4
        assert len(info['actions'])==12 and all(any(a.endswith(n) for a in info['actions']) for n in frames)
        if cfg.get('saddle') and cfg['saddle'].get('pos_gltf_m'):
            req={cfg['saddle'].get('socket_bone','saddle_socket'),'seat','grip_L','grip_R','stirrup_L','stirrup_R'}
            assert req.issubset(set(info.get('socket_bones',[]))),f'Missing socket bones in FBX: {req-set(info.get("socket_bones",[]))}'
        print('FBX reimport checked',flush=True)
    finally:
        if owned_lock and lock.exists() and lock.read_text(encoding='utf8',errors='ignore')=='dragonpipe':
            lock.unlink()
