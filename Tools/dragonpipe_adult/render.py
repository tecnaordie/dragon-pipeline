"""Texture-mapped, depth-tested contact sheets from the shipped glTF tracks."""
from pipeline import *
import zlib
def png_read(b):
    w,h,d,kind,_,_,interlace=struct.unpack('>IIBBBBB',b[16:29])
    assert not interlace and d==8 and kind in (2,6) and w==h==4096
    i=8
    parts=[]
    while i<len(b):
        size=struct.unpack('>I',b[i:i+4])[0]
        if b[i+4:i+8]==b'IDAT':parts.append(b[i+8:i+8+size])
        i+=size+12
    src=np.frombuffer(zlib.decompress(b''.join(parts)),np.uint8)
    channels=3 if kind==2 else 4
    assert len(src)==h*(w*channels+1)
    tex=np.empty((h,w,channels),np.uint8)
    call('unfilter',w,h,channels,src,tex)
    return np.ascontiguousarray(tex[:,:,:3])

def save(name,rgb):
    def chunk(tag,data):
        return struct.pack('>I',len(data))+tag+data+struct.pack('>I',zlib.crc32(tag+data))
    h,w,_=rgb.shape
    raw=b''.join(b'\0'+r.tobytes() for r in rgb)
    (qa/(name+'.png')).write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',w,h,8,2,0,0,0))+
                                chunk(b'IDAT',zlib.compress(raw,4))+chunk(b'IEND',b''))

def digits(im,v):
    for k,ch in enumerate(str(v)):
        for y,row in enumerate(['75557','26227','71747','71717','55711','74717','74757','71111','75757','75717'][int(ch)]):
            for x in range(3):
                if int(row)&(4>>x):im[6+2*y:8+2*y,6+8*k+2*x:8+8*k+2*x]=[156,193,207]

views=[np.array([X,-Y,Z]),np.array([-Z,-Y,X]),np.array([X,Z,Y])]
oblique=views[0]@ry(-39) 
def sheet(name,rows,wh,tex,labels=None):
    w,h=wh
    result=[]
    for view,items,center,extent in rows:
        row=[]
        points=[q@view.T for q,*_ in items]
        if center is None:
            lo=np.min([q.min(0) for q in points],0)
            hi=np.max([q.max(0) for q in points],0)
            if view[1,1]<-.9:hi[1]=max(hi[1],-ground)
            mid=(lo+hi)*.5
            zoom=.885*min(w/(hi[0]-lo[0]),h/(hi[1]-lo[1]))
        else:zoom=w/extent
        for col,(q,(_,n,f,uv,color)) in enumerate(zip(points,items)):
            if center is not None:mid=view@center[col]
            p=np.ascontiguousarray((q-mid)*zoom*2+[w,h,0],dtype='f')
            normals=np.ascontiguousarray(n@view.T,dtype='f')
            im=np.empty((2*h,2*w,3),np.uint8)
            im[:]=[25,34,46]
            if view[1,1]<-.9:
                floor=int((-ground-mid[1])*zoom*2+h)
                if 0<=floor<2*h:
                    im[floor:]=[37,49,61]
                    im[floor:floor+3]=[137,184,179]
                    for tick in range(0,w*2,40):im[floor:floor+9,tick:tick+2]=[137,184,179]
            elif np.array_equal(view,views[2]) and center is None:
                im[:,w:w+2]=[71,94,111]
                im[h:h+2]=[71,94,111]
            call('raster',2*w,2*h,im,len(f),f,p,normals,uv,tex,len(tex),color)
            small=(im.reshape(h,2,w,2,3).sum(axis=(1,3))//4).astype(np.uint8)
            if labels is not None:digits(small,labels[col])
            small[-2:]=small[:,:2]=[10,18,26]
            row.append(small)
        result.append(np.concatenate(row,1))
    save(name,np.concatenate(result))

def sheets():
    g,data=read(out/f'{species}_game.glb')
    tracks=sample_tracks(g,data)
    v=g['bufferViews'][g['images'][0]['bufferView']]
    tex=png_read(data[v['byteOffset']:v['byteOffset']+v['byteLength']])
    def mesh(i):
        a=g['meshes'][i]['primitives'][0]['attributes']
        p,j,w,f=load_mesh(g,data,i)
        normal,uv=[acc(g,data,a[n]) for n in ('NORMAL','TEXCOORD_0')]
        def apply(m,color=None):
            return (mesh_pose(p,j,w,m),mesh_pose(normal,j,w,m,False),f,uv,color)
        return apply,j,w
    apply,j,w=mesh(0)
    for key,seq in tracks.items():
        end=len(seq)-1
        labels=np.linspace(0,end,8,endpoint=key not in loops).round().astype(int)
        if key=='eat_headshake':labels=np.rint(np.array([0,.16,.31,.5,.65,.74,.84,1])*end).astype(int)
        items=[apply(seq[k]) for k in labels]
        sheet('sheet_'+key,[(v,items,None,None) for v in views],(256,208),tex,labels)
        def anchors(bone,offset):
            i=idx[bone]
            return [seq[k,i]@np.r_[H[i]+np.array(offset)*scale,1] for k in labels]
        if key in ('blink','roar','sleep','eat_headshake'):
            centers=anchors('head',[0,-.009,.155])
            sheet('face_'+key,[(v,items,centers,.345*scale) for v in [oblique,views[1]]],(246,226),tex,labels)
        if key in ('walk','takeoff','wing_flap_loop','run','land'):
            # Include diagonal support, deepest compression and both stroke limits.
            labels={'walk':[0,5,10,14,18,24,28,32],'run':[0,3,6,8,10,13,16,18],
                    'takeoff':[0,12,15,20,27,32,40,54],'wing_flap_loop':[0,5,11,14,18,22,27,32],
                    'land':[0,13,22,30,34,40,45,54]}[key]
            labels=np.rint(np.array(labels)*end/{'walk':36,'run':20}.get(key,end)).astype(int)
            items=[apply(seq[k]) for k in labels]
            rows=[]
            for bone,offset,angle in [('wing_root_L',[.055,.06,-.035],68),('thigh_L',[0,0,.015],102),('tail_01',[.02,0,-.05],141)]:
                rows.append((views[0]@ry(-angle),items,anchors(bone,offset),.42*scale))
            sheet('joints_'+key,rows,(232,202),tex,labels)
        print('rendered',key,flush=True)
    colors=[(('wing_finger',),[245,175,75]),(('wing_membrane',),[65,189,209]),
            (('wing_',),[128,110,216]),(('tail',),[238,113,104]),(('neck',),[97,202,126]),
            (('thigh','hip','shin','foot','ball','toe_hind','claw_hind'),[226,129,204]),
            (('upperarm','forearm','clavicle','hand','toe_front','claw_front','shoulder'),[75,151,234]),
            (('spine','pelvis','chest','belly'),[224,205,123]),(('jaw','tongue','lip_lower'),[204,70,65])]
    palette=np.array([next((c for group,c in colors if n.startswith(group)),[179,197,207]) for n in names],'f')
    bind=np.ascontiguousarray(np.tile(np.eye(4,dtype='f')[:3],(nb,1,1)))
    color=(palette[j]*w[:,:,None]).sum(1)
    items=[apply(m,color) for m in [bind,tracks['walk'][12],tracks['glide'][0]]]
    sheet('weights',[(v,items,None,None) for v in (views[0],views[1],views[2])],(500,355),tex)
    rows=[]
    for k in range(0,len(colors),3):
        groupitems=[]
        for group,_ in colors[k:k+3]:
            heat=(np.array([n.startswith(group) for n in names])[j]*w).sum(1)
            col=np.array([44,60,83],'f')+heat[:,None]*np.array([195,119,-40],'f')
            groupitems.append(apply(bind,col))
        rows.extend([(v,groupitems,None,None) for v in (oblique,views[2])])
    sheet('influences',rows,(460,305),tex)
    lods=[mesh(i)[0] for i in range(4)]
    sheet('lods',[(oblique,[fn(tracks[key][f]) for fn in lods],None,None)
                  for key,f in [('walk',8),('glide',0),('sleep',0)]],(395,318),tex)

