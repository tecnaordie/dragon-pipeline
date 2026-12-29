"""Adult articulation on the measured, geodesically bound dragonpipe source."""
from pathlib import Path
import json, sys, os, re, ctypes as ct
import numpy as np

HERE = Path(__file__).resolve().parent
species = sys.argv[1]
if not re.fullmatch(r'[a-z0-9_]+_adult(_v\d+)?', species):
    raise ValueError('Expected a species_adult config')
cfg = json.loads((HERE/'species'/f'{species}.json').read_text(encoding='utf8'))
if cfg.get('inherit'):
    # Per-species JSON lists only its differences; saddle placement is never inherited.
    _base = json.loads((HERE/'species'/f"{cfg['inherit']}.json").read_text(encoding='utf8'))
    _base.pop('saddle', None)
    cfg = {**_base, **{k: ({**_base[k], **v} if isinstance(v, dict) and isinstance(_base.get(k), dict) else v) for k, v in cfg.items()}}
assert cfg['species'] == species
os.environ['DRAGONPIPE_SPECIES'] = species
sys.path.insert(0, str(HERE.parent/'dragonpipe'))
if cfg.get('precursor_cfg'):
    import types, shutil
    _project = HERE.parents[1]
    _pcfg = json.loads((HERE/'species'/cfg['precursor_cfg']).read_text(encoding='utf8'))
    _smod = types.ModuleType('settings')
    _smod.SCRIPTS = HERE/'species'
    _smod.PROJECT = _project
    _smod.SPECIES = species
    _smod.CFG = _pcfg
    _smod.ROOT = (_project/'work'/species).resolve()
    _smod.SRC, _smod.REF, _smod.WORK, _smod.OUT = [(_project/_pcfg[k]).resolve() for k in ('src', 'ref', 'work_dir', 'out_dir')]
    _smod.QA = _smod.WORK/'qa'
    _smod.GROUND, _smod.FINGERS, _smod.NAME = _pcfg['ground_y'], _pcfg['wing_fingers'], _pcfg['name']
    _smod.BLENDER = os.environ.get('BLENDER') or shutil.which('blender') or 'blender'
    sys.modules['settings'] = _smod
import rig_core as base
from mh_common import read, write, acc, add_acc, jdump
from rig_core import rotm, quat
from wing_rule import zero_wing, HEAD_PREFIX
out = (base.PROJECT/cfg['out_dir']).resolve() if cfg.get('out_dir') else (base.ROOT/'final_v2')
qa = (base.PROJECT/cfg['qa_dir']).resolve() if cfg.get('qa_dir') else (base.PROJECT/'qa'/species.replace('_adult','')/'pipeline_adult_v2')
for folder in (out, qa):
    folder.mkdir(exist_ok=True, parents=True)
native = ct.CDLL(str(HERE/'native.dll'))

def call(fn, *args):
    values = []
    for a in args:
        if isinstance(a, np.ndarray):
            assert a.flags.c_contiguous
            a = ct.c_void_p(a.ctypes.data)
        elif isinstance(a, float):
            a = ct.c_float(a)
        values.append(a)
    getattr(native, fn)(*values)

def extend():
    # Split the thorax along its measured arc. Keep the original distal frame.
    bones = []
    for old in base.BONES:
        b = old.copy()
        n = b['name']
        if b['parent'] == 'spine_03':
            b['parent'] = 'spine_05'
        if n == 'spine_03':
            pts = np.linspace(b['head'], b['tail'], 4)
            for k in range(3):
                bones.append(dict(b, name=f'spine_0{k+3}', parent=f'spine_0{k+2}',
                                  head=pts[k].tolist(), tail=pts[k+1].tolist()))
            continue
        if n in ('wing_root_L','wing_root_R'):
            name = 'wing_scapula_'+n[-1]
            a = np.array(b['head'])
            bones.append(dict(name=name, parent='spine_04', kind='seg',
                              head=(a*.55 + .45*base.H[base.NI['spine_03']]).tolist(), tail=b['head']))
            b['parent'] = name
        bones.append(b)
    if cfg.get('saddle') and cfg['saddle'].get('pos_gltf_m'):
        sad = cfg['saddle']
        sizes = json.loads((base.PROJECT/'work/dragon_saddle/final/saddle_sizes.json').read_text(encoding='utf8'))
        markers = sizes[sad['size_class']]['marker_positions_m']
        S = float(sad.get('dragon_preview_scale', 3.813))
        p_rad = np.radians(float(sad.get('pitch_deg', 0.0)))
        cp, sp_ = float(np.cos(p_rad)), float(np.sin(p_rad))
        R_p = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp_], [0.0, sp_, cp]])
        # Bone Y axis points along -Z_gltf (= +Y_blender) so bone X=+X_bl, Y=+Y_bl, Z=+Z_bl matches SaddleRig
        y_ax = R_p @ np.array([0.0, 0.0, -1.0])
        pos0 = np.array(sad['pos_gltf_m'], dtype=float)
        sock_name = sad.get('socket_bone', 'saddle_socket')
        bones.append(dict(name=sock_name, parent=sad.get('parent_bone', 'spine_02'), kind='socket',
                          head=pos0.tolist(), tail=(pos0 + 0.05 * y_ax).tolist(), xref=[1.0, 0.0, 0.0]))
        for mname in ('seat', 'grip_L', 'grip_R', 'stirrup_L', 'stirrup_R'):
            mpos = pos0 + (R_p @ (np.array(markers[mname], dtype=float) / S))
            bones.append(dict(name=mname, parent=sock_name, kind='socket',
                              head=mpos.tolist(), tail=(mpos + 0.03 * y_ax).tolist(), xref=[1.0, 0.0, 0.0]))
    return bones

bones = extend()
names = [b['name'] for b in bones]
idx = {n:i for i,n in enumerate(names)}
nb = len(names)
par = np.array([idx.get(b['parent'],-1) for b in bones])
assert (par < np.arange(nb)).all(),[(n,par[i]) for i,n in enumerate(names) if par[i]>=i]
H = np.array([b['head'] for b in bones])
T = np.array([b['tail'] for b in bones])
rest = np.stack([base.REST[base.NI[n if n in base.NI else 'spine_03']].copy() for n in names])
rest[:,:3,3] = H
for i,n in enumerate(names):
    if 'scapula' in n:
        y = T[i]-H[i]
        y /= np.linalg.norm(y)
        x = np.cross(y,[0,0,1])
        x /= np.linalg.norm(x)
        rest[i,:3,:3] = np.stack([x,y,np.cross(x,y)],1)
    elif bones[i]['kind'] == 'socket':
        y = T[i]-H[i]
        y /= np.linalg.norm(y)
        x = np.array([1.0, 0.0, 0.0])
        x = x - (x @ y) * y
        x /= np.linalg.norm(x)
        rest[i,:3,:3] = np.stack([x,y,np.cross(x,y)],1)
inv = np.linalg.inv(rest)
local = inv[par] @ rest
local[0] = rest[0]
ground = H[0,1]
scale = (H[idx['pelvis'],1]-ground)/.415
eyes = json.loads((base.WORK/'face_meta.json').read_text())['eyes']
X,Y,Z = np.eye(3)
def rx(x): return rotm(X,x)
def ry(x): return rotm(Y,x)
def rz(x): return rotm(Z,x)
def ease(x):
    x = min(1,max(0,x))
    return x*x*(3-2*x)
def ramp(t,a,b): return ease((t-a)/(b-a))
def peak(t,a,b,c): return ramp(t,a,b)-ramp(t,b,c)
def curve(t, keys):
    return keys[0][1]+sum((v-u)*ramp(t,a,b) for (a,u),(b,v) in zip(keys,keys[1:]))

frames = dict(idle=96,walk=cfg['walk']['frames'],run=cfg['run']['frames'],sleep=120,roar=72,
              wing_flap_loop=32,takeoff=54,glide=72,land=54,eat_headshake=78,tail_wag=54,blink=14)
loops = {'idle','walk','run','sleep','wing_flap_loop','glide','tail_wag','blink'}

def frame(axis,normal):
    a=axis/np.linalg.norm(axis)
    n=normal-a*(normal@a)
    n/=np.linalg.norm(n)
    return np.stack([a,n,np.cross(a,n)],1)

def axis(v,deg):
    """Rotation of deg degrees about vector v."""
    x,y,z=v/np.linalg.norm(v)
    a=np.radians(deg);K=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return np.eye(3)+np.sin(a)*K+(1-np.cos(a))*(K@K)

def folded_wings(sl):
    """Designed rest fold: every wing bone gets a target direction in the chest frame, membrane plane facing out.
    No free twist, so the wing cannot coil: upper arm back, forearm forward (Z fold), fingers trailing along the flank."""
    def aim(pitch,out,back=True):
        a,b=np.radians(pitch),np.radians(out)
        return np.array([sign*np.sin(b)*np.cos(a),np.sin(a),(-1 if back else 1)*np.cos(b)*np.cos(a)])
    result={}
    for side,sign in [('L',1),('R',-1)]:
        h=H[idx['wing_hand_'+side]]
        first,last=(T[idx[f'wing_finger_{k}_03_{side}']]-h for k in (1,base.FINGERS))
        dorsal=np.cross(first,last)
        if dorsal[2]>0:dorsal=-dorsal
        facing=np.array([sign*1.,sl.get('wing_face_up',.45),0.])
        if sl.get('fold2d',0):
            # Planar fold for big wings: every bone only turns inside the rest wing plane (fan closes, arm makes a Z),
            # then the whole folded wing is placed rigidly. No twist, so the membrane cannot crumple.
            n=dorsal/np.linalg.norm(dorsal)
            span=T[idx[f'wing_finger_{(base.FINGERS+1)//2}_03_{side}']]-H[idx['wing_upperarm_'+side]]
            e1=span-n*(span@n); e1/=np.linalg.norm(e1); e2=np.cross(n,e1)
            def ang(v):return np.degrees(np.arctan2(v@e2,v@e1))
            back=np.array([0.,0.,-1.]); back-=n*(back@n); back/=np.linalg.norm(back)
            close=sl.get('fold_close',.85)
            def put(name,target):
                i=idx[name]
                delta=(target-ang(T[i]-H[i])+180)%360-180
                return axis(n,delta*close)
            out_face=np.array([sign*1.,sl.get('wing_face_up',.45),0.]); out_face/=np.linalg.norm(out_face)
            yaw,pitch=np.radians(sl.get('bl_yaw_'+side,sl.get('fold_yaw',4))),np.radians(sl.get('bl_pitch_'+side,sl.get('fold_pitch',4)))
            d=np.array([sign*np.sin(yaw)*np.cos(pitch),np.sin(pitch),-np.cos(yaw)*np.cos(pitch)])
            Q=frame(d,out_face)@frame(back,n).T
            b=ang(back)
            result[idx['wing_upperarm_'+side]]=Q@put('wing_upperarm_'+side,b+sl.get('fold_upper',0))
            result[idx['wing_forearm_'+side]]=Q@put('wing_forearm_'+side,b+180+sl.get('fold_fore',0))
            result[idx['wing_hand_'+side]]=Q@put('wing_hand_'+side,b+sl.get('fold_hand',0))
            for finger in range(1,base.FINGERS+1):
                t=(finger-1)/max(base.FINGERS-1,1)
                # One rotation per ray (taken from its middle segment): the ray keeps its own curve.
                r=Q@put(f'wing_finger_{finger}_02_{side}',b+sl.get('fold_fan',10)*(t-.5))
                for seg in range(1,4):
                    result[idx[f'wing_finger_{finger}_{seg:02}_{side}']]=r
                    membrane=f'wing_membrane_{finger}_{seg:02}_{side}'
                    if membrane in idx:result[idx[membrane]]=r
            continue
        if sl.get('blanket_'+side,sl.get('blanket',0)):
            # Blanket wing: the membrane stays open (rest shape), the whole wing is laid over the body almost rigidly,
            # so nothing can crumple. A small bend per joint lets it follow the back and the curl.
            span=T[idx[f'wing_finger_{(base.FINGERS+1)//2}_03_{side}']]-H[idx['wing_upperarm_'+side]]
            out_face=np.array([sign*1.,sl.get('bl_up_'+side,sl.get('bl_up',1.)),0.]); out_face/=np.linalg.norm(out_face)
            yaw,pitch=np.radians(sl.get('bl_yaw_'+side,sl.get('bl_yaw',0))),np.radians(sl.get('bl_pitch_'+side,sl.get('bl_pitch',-8)))
            d=np.array([sign*np.sin(yaw)*np.cos(pitch),np.sin(pitch),-np.cos(yaw)*np.cos(pitch)])
            Q=frame(d,out_face)@frame(span,dorsal).T
            def bend(deg):return ry(sign*sl.get('bl_wrap_'+side,sl.get('bl_wrap',0))*deg/max(sl.get('bl_curl',6),1e-6))@axis(d,sign*deg)
            for name,level in [('wing_upperarm',0),('wing_forearm',1),('wing_hand',2)]:
                result[idx[name+'_'+side]]=bend(sl.get('bl_curl',6)*level)@Q
            for finger in range(1,base.FINGERS+1):
                for seg in range(1,4):
                    r=bend(sl.get('bl_curl',6)*(2+seg))@Q
                    result[idx[f'wing_finger_{finger}_{seg:02}_{side}']]=r
                    membrane=f'wing_membrane_{finger}_{seg:02}_{side}'
                    if membrane in idx:result[idx[membrane]]=r
            continue
        def turn(name,target):
            i=idx[name+'_'+side]
            result[i]=frame(target,facing)@frame(T[i]-H[i],dorsal).T
        turn('wing_upperarm',aim(sl.get('arm_pitch',25),sl.get('arm_out',14)))
        turn('wing_forearm',aim(sl.get('fore_pitch',28),sl.get('fore_out',6),False))
        turn('wing_hand',aim(sl.get('hand_pitch',5),sl.get('hand_out',8)))
        for finger in range(1,base.FINGERS+1):
            t=(finger-1)/max(base.FINGERS-1,1)
            for seg in range(1,4):
                # Fingers droop toward the tip and wrap with the curled body.
                d=ry(sign*sl.get('finger_wrap',14)*(seg-1))@aim(-sl.get('finger_pitch',4)-sl.get('finger_fan',14)*t-sl.get('finger_droop',3)*(seg-1),sl.get('finger_out',8)-3*t)
                name=f'wing_finger_{finger}_{seg:02}'
                turn(name,d)
                membrane=f'wing_membrane_{finger}_{seg:02}_{side}'
                if membrane in idx:result[idx[membrane]]=result[idx[name+'_'+side]]
    return result

def pose(clip,u):
    # Child rotations are deltas expressed in the parent's transported rest axes.
    phase = 2*np.pi*u
    sin,cos = np.sin,np.cos
    s,c,b = sin(phase),cos(phase),cos(phase*2)
    drop = -.012
    dx = yaw = roll = pitch = bend = chest = nod = turn = look = 0.
    wave = curl = tail_up = wag = 0.
    tail_tip = -.25
    spread = stroke = flex = trail = reach = close = jaw = 0.
    breath = wing_bob = flare = push = 0.
    gait = clip in ('walk','run')
    sleeping = clip=='sleep'
    if clip=='idle':
        breath=s
        nod,look,turn=3*s,-1.8*s,6*sin(phase-.3)
        wag=16
        wing_bob=2.2*sin(phase-.6)
        close=peak(u,.62,.66,.73)
    if gait:
        fast=clip=='run'
        g=cfg[clip]
        # Vertical forces peak twice per stride. Diagonal legs share a clock.
        drop=(-.057+.033*cos(phase*2+.9)) if fast else (-.042+.019*cos(phase*2+.35))
        dx=(.015 if fast else .021)*s
        yaw=(9 if fast else 8)*c
        roll=(4 if fast else 5)*s
        pitch=(6*b+4 if fast else 2.8*b)
        bend=-2*yaw
        chest=-pitch*.68+2*sin(phase*2-.7)
        nod=(10 if fast else 6)*sin(phase*2-.7)+(13 if fast else 5)
        look=-nod*.74
        turn=.85*yaw
        wave=12 if fast else 29
        tail_up=10 if fast else 4
        wing_bob=(3 if fast else 4)*sin(phase*2-.9)
    if sleeping:
        sl=cfg['sleep']
        drop=-sl['drop']+.004*s
        breath=.7*s
        bend=sl['turn']
        nod=sl['neck']+.6*s
        turn=sl.get('head_turn',91)
        look=sl.get('look',-120)
        pitch=sl.get('body_pitch',0)
        roll=sl.get('body_roll',0)
        jaw=-12
        curl=sl['tail']
        tail_up,tail_tip=sl.get('tail_up',9),sl.get('tail_tip',-.25)
        close=1
        wing_bob=6+1.3*s
    if clip=='roar':
        a=ramp(u,.13,.36)-ramp(u,.72,1)
        pre=peak(u,0,.13,.30)
        jaw=cfg['jaw_open']*a
        nod=14*pre-20*a
        look=6*pre-12*a+2*sin(phase*6)*a
        chest=-6*a
        spread=.52*a
        stroke=22*a
        breath=1.9*a
        tail_up=6*a
        drop-=.038*pre
    if clip in ('glide','wing_flap_loop','takeoff','land'):
        air=1
        if clip=='takeoff':
            crouch=peak(u,.02,.23,.40)
            air=ramp(u,.29,.78)
            push=peak(u,.21,.38,.53)
            drop=-.012*(1-air)-.127*crouch+cfg['altitude']*air
            spread=ramp(u,.01,.26)
            stroke=curve(u,[(0,0),(.28,49),(.51,-32),(.74,22),(1,0)])
            trail=ramp(u,.35,.68)
            pitch=-16*peak(u,.23,.48,.93)
            nod=13*crouch
            flex=12*peak(u,.49,.66,.85)
        elif clip=='land':
            air=1-ramp(u,.10,.64)
            impact=peak(u,.58,.74,1)
            drop=cfg['altitude']*air-.012*(1-air)-.115*impact
            reach=peak(u,.17,.44,.64)
            trail=1-ramp(u,.04,.44)
            spread=1-ramp(u,.66,1)
            flare=peak(u,0,.41,.77)
            stroke=42*flare+10*impact
            pitch=-13*flare+4*impact
            nod=14*impact
        elif clip=='glide':
            trail=spread=1
            drop=cfg['altitude']+.016*s
            stroke=2.5*s
            roll=2.8*s
            turn=-2*s
            wave=0
            nod=2*s
            curl=7*s
        else:
            trail=spread=1
            stroke=curve(u,[(0,46),(.36,-38),(1,46)])
            flex=24*peak(u,.36,.67,1)-7*peak(u,0,.21,.36)
            drop=cfg['altitude']-.065*stroke/44
            nod=4*sin(phase-.35)
        pitch-=5*air
        nod+=47*air
        look=-.88*nod
        tail_up=12*air
    if clip=='eat_headshake':
        down=ramp(u,0,.26)-ramp(u,.53,.76)
        # no side-to-side shake: it reads as "I do not like this food". Run dragonpipe/eat_happy.py on the finished GLB for chewing, swallow, happy eyes, nod and tail wag
        nod=58*down
        look=-18*down
        jaw=16*(.5-.5*cos(phase*6))*down
        drop-=.054*down
        chest=6*down
        wag=9
    if clip=='tail_wag':
        wag=63
        yaw=-3*s
        bend=4*s
        turn=-5*s
        breath=.5*s
    if clip=='blink':
        close=ramp(u,.07,.30)-ramp(u,.49,.94)
    R={'pelvis':ry(yaw)@rz(roll)@rx(pitch),'head':rx(look),'jaw':rx(jaw)}
    if sleeping:R['head']=ry(sl.get('head_yaw',0))@rz(sl.get('head_roll',0))@rx(look+.8*s)
    shift={'pelvis':np.array([dx,drop,0])*scale,'chest_breath':np.array([0,-.014,.011])*scale*breath,
           'belly_breath':np.array([0,-.009,0])*scale*breath}
    if sleeping:
        shift['neck_01'] = np.array([0, sl['chin_clearance'], 0]) * scale
        # Sleeping wings telescope a little: shorter fingers fold neatly instead of trailing past the hips.
        for i,n in enumerate(names):
            if n.startswith(('wing_finger_','wing_membrane_','wing_hand_','wing_forearm_')) and ('_01_' not in n):
                shift[n]=(H[par[i]]-H[i])*(1-sl.get('wing_short',1.))
    for k in range(5):
        R[f'spine_{k+1:02}']=ry(bend*[.23,.29,.19,.16,.13][k])@rx(chest/5)@rz(-roll*.36)
    for k in range(6):
        R[f'neck_{k+1:02}']=ry(turn/6)@rx(nod*[.14,.18,.21,.21,.16,.10][k])@rz(roll*.12)
        if sleeping:
            # Place yaw in the horizontal plane before pitching the neck.
            def arc(t):return ry(turn*t)@rx(nod*t)
            ts=[0,.10,.26,.49,.71,.89,1.]
            R[f'neck_{k+1:02}']=arc(ts[k]).T@arc(ts[k+1])
    for k in range(14):
        t=k/13
        delay=phase-.48-2.5*t
        angle=curl/14+(wave*cos(delay)+wag*sin(delay))*(.55+.9*t)/14
        R[f'tail_{k+1:02}']=ry(angle)@rx(tail_up*(1 if k<4 else tail_tip)/4)
    for k in range(4):
        R[f'tongue_{k+1:02}']=rx(-jaw*.085)
    for side,sign in [('L',1),('R',-1)]:
        eye=eyes[side]
        for part in ('Upper','Lower'):
            R[f'eyelid_{part.lower()}_{side}']=rotm(eye['lid_axis_right'],eye['lids'][part]['close_rotation_deg']*cfg['lid_overlap']*close)
        # Transport the entire fan in one frame. Its membrane helpers inherit
        # the same wrist motion, with a small differential fold on recovery.
        w=cfg['wing']
        if sleeping:w={**w,**{'fold_'+k:sl['wing_'+k] for k in ('sweep','lean','roll') if 'wing_'+k in sl}}
        sweep=(1-spread)*w['fold_sweep']+spread*w['spread_sweep']-10*flare
        twist=(1-spread)*w['fold_lean']+spread*w['spread_twist']
        bank=(1-spread)*w['fold_roll']+spread*w['spread_roll']+wing_bob
        scap=ry(sign*sweep*.15)@rz(sign*stroke*.15)
        root=ry(sign*sweep*.12)@rz(sign*stroke*.12)
        fan=ry(sl.get('wing_follow',-.58)*bend+sign*sl.get('wing_asym',0) if sleeping else 0)@rx(sl['drape_pitch'] if sleeping else 0)@rz(sign*stroke)@ry(sign*sweep)@rx(twist)@rz(sign*bank)
        R['wing_scapula_'+side]=scap
        R['wing_root_'+side]=root
        R['wing_upperarm_'+side]=(scap@root).T@fan
        reach_back=np.array([sign*(.135*(1-spread)+.071*spread+.125*max(0,stroke/46)**2+.062*flare),.019,-.020*(1-spread)])*scale
        if sleeping:reach_back=np.array([sign*sl.get('wing_hug',0.),0,0])*scale
        shift['wing_root_'+side]=scap.T@reach_back*.24
        shift['wing_upperarm_'+side]=reach_back*.76
        # Flex the elbow caudally, then rotate the fan as a unit around its wrist.
        fold=1-spread
        def extra(key):   # optional sleep-only yaw/roll so wings with another rest pose can still fold
            return ry(sign*sl.get(key+'_yaw',0))@rz(sign*sl.get(key+'_roll',0)) if sleeping else np.eye(3)
        elbow=fan.T@extra('elbow')@rx((sl['elbow'] if sleeping else -31)*fold)@fan
        tuck=fan.T@extra('wrist')@extra('elbow')@rx((sl['wrist'] if sleeping else 9)*fold)@fan
        R['wing_forearm_'+side]=elbow@rz(-sign*flex*.32)
        R['wing_hand_'+side]=elbow.T@tuck@rz(-sign*flex*.35)
        for finger in range(1,base.FINGERS+1):
            fraction=(finger-1)/max(base.FINGERS-1,1)
            def fold_rotation(t):
                # The inner rays tuck back beneath the distal ones during rest.
                angle=((sl['ray_inner']*(1-t)+sl['ray_outer']*t) if sleeping else (10-16*t))*fold
                gather=ry(sign*(sl.get('gather_inner',0)*(1-t)+sl.get('gather_outer',0)*t)) if sleeping else np.eye(3)
                return fan.T@gather@rx(angle)@fan@ry(sign*flex*.36)@rz(-sign*flex*.33)
            R[f'wing_finger_{finger}_01_{side}']=fold_rotation(fraction)
            R[f'wing_membrane_{finger}_01_{side}']=fold_rotation(max(0,fraction-.5/max(base.FINGERS-1,1)))
    # Absolute ankle targets enforce stance even beyond nominal IK reach.
    targets={}
    for side,sign in [('L',1),('R',-1)]:
        for front,limb in [(True,('upperarm','forearm','hand')),(False,('thigh','shin','foot'))]:
            a,m,f=[idx[name+'_'+side] for name in limb]
            y=z=x=toe=0.
            if gait:
                t=(u+(.5 if front!=(sign==1) else 0))%1
                duty=g['stance']
                if t<duty:
                    z=g['travel']*(.5-t/duty)
                else:
                    v=(t-duty)/(1-duty)
                    y=g['lift']*sin(np.pi*v)**2
                    z=g['travel']*(ease(v)-.5)
                    toe=-13*sin(2*np.pi*v)*sin(np.pi*v)
                    x=.016*sign*sin(np.pi*v)**2
            if sleeping:
                z=sl.get('front_z',.165) if front else sl.get('hind_z',.095)
                x=sl.get('front_x' if front else 'leg_x',.022)*sign
            z+=(-.24 if front else -.245)*trail+.142*reach
            y+=(.174 if front else .162)*trail+.045*reach
            toe+=74*trail-14*reach
            targets[a]=(m,f,x,y,z,toe,front)
    D=np.tile(np.eye(4),(nb,1,1))
    overrides={}
    folded=folded_wings(cfg['sleep']) if sleeping else {}
    for i,n in enumerate(names):
        p=par[i]
        parent=D[p] if p>=0 else np.eye(4)
        rot=parent[:3,:3]
        pivot=rot@H[i]+parent[:3,3]
        if n in shift:pivot+=rot@shift[n]
        r=rot@R[n] if n in R else rot
        if i in targets:
            m,f,x,y,z,toe,front=targets[i]
            sign=np.sign(H[i,0])
            target=H[f]+np.array([x,y+.00080,z])*scale
            target[1]+=max(0,drop)*(.0 if gait else 1)
            target[1]-=push*.042*scale
            target[1]=max(target[1],H[f,1]+.00080*scale)
            if sleeping:
                target=rot@(H[f]-H[i])+pivot
                target[1]=H[f,1]+.0005*scale
                target+=rot@np.array([x,0,z])*scale
            delta=target-pivot
            d=np.linalg.norm(delta)
            unit=delta/d
            l1,l2=np.linalg.norm(H[m]-H[i]),np.linalg.norm(H[f]-H[m])
            pole=rot@np.array([.18*np.sign(H[i,0]),0,-1 if front else 1])
            pole-=unit*(pole@unit)
            pole/=np.linalg.norm(pole)
            span=min(d,l1+l2-.0001)
            mid=(l1*l1-l2*l2+span*span)/(2*span)
            knee=pivot+unit*(mid+.5*(d-span))+pole*np.sqrt(max(0,l1*l1-mid*mid))
            def aim(k,vec):
                M=rest[k].copy()
                M[:3,:3]=rot@M[:3,:3]
                base._aim(M,vec)
                return M[:3,:3]@rest[k,:3,:3].T
            r=aim(i,knee-pivot)
            overrides[m]=(knee,aim(m,target-knee))
            overrides[f]=(target,(ry((bend if front else 0)+sign*sl.get('paw_turn' if front else 'hind_turn',0)) if sleeping else np.eye(3))@rx(toe))
        if i in overrides:pivot,r=overrides[i]
        if sleeping and i in folded:r=D[idx['spine_04'],:3,:3]@folded[i]
        D[i,:3,:3]=r
        D[i,:3,3]=pivot-r@H[i]
    return D

def bake():
    result={}
    # Measured per species by the `ground` step: small lift of everything but the root.
    lift_file=out/'ground_lift.json'
    lifts=json.loads(lift_file.read_text()) if lift_file.exists() else {}
    for key,n in frames.items():
        raw=np.stack([pose(key,f/n) for f in range(n+1)])
        if key in lifts:raw[:,1:,1,3]+=np.array(lifts[key])[:,None]
        world=raw@rest
        trs=np.linalg.inv(world[:,par])@world
        trs[:,0]=local[0]
        q=np.array([[quat(r) for r in row] for row in trs[:,:,:3,:3]],np.float32)
        for k in range(1,len(q)):
            q[k,(q[k]*q[k-1]).sum(1)<0]*=-1
        result[key]=(trs[:,:,:3,3].astype('f'),q)
        if key in loops:assert np.allclose(raw[0],raw[-1],atol=1e-6),key
    for x,y in [('takeoff','glide'),('glide','land')]:
        assert np.allclose(pose(x,1),pose(y,0),atol=1e-6)
        # Quaternions q and -q encode one orientation. Match the actual keys too.
        prev,current=result[x][1],result[y][1]
        current[:,(prev[-1]*current[0]).sum(1)<0]*=-1
        for a,b in zip(result[x],result[y]):assert np.allclose(a[-1],b[0],atol=1e-6)
    return result
