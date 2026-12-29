"""Bind, serialize, then audit the serialized animation tracks."""
from adult import *
from glbskin import qmat
import struct
from scipy.spatial import cKDTree
from mouth import split, replace

def load_mesh(g,data,mi):
    pr=g['meshes'][mi]['primitives'][0]
    a=pr['attributes']
    p,j,w=[acc(g,data,a[n]).copy() for n in ('POSITION','JOINTS_0','WEIGHTS_0')]
    f=acc(g,data,pr['indices']).reshape(-1,3).astype('i')
    return p,j,w,f

def weld(p,f):
    _,first,ids=np.unique(p,axis=0,return_index=True,return_inverse=True)
    t=ids.ravel()[f]
    edges=np.concatenate([t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]])
    edges.sort(axis=1)
    edges=np.unique(edges[edges[:,0]!=edges[:,1]],axis=0).astype('i')
    return first,ids.ravel(),np.ascontiguousarray(edges)

def sample_tracks(g,data):
    # Reconstruct FK from the joint channels, including constant offsets.
    skin=g['skins'][0]
    js=skin['joints']
    ni={j:i for i,j in enumerate(js)}
    assert [g['nodes'][j]['name'] for j in js]==names
    ib=acc(g,data,skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1)
    result={}
    for a in g['animations']:
        key=a['name']
        n=frames[key]+1
        m=np.tile(local,(n,1,1,1))
        for ch in a['channels']:
            s=a['samplers'][ch['sampler']]
            q=acc(g,data,s['output']).astype(float)
            i=ni[ch['target']['node']]
            if ch['target']['path']=='rotation':
                m[:,i,:3,:3]=[qmat(x) for x in q]
            else:
                m[:,i,:3,3]=q
        for i in range(1,nb):m[:,i]=m[:,par[i]]@m[:,i]
        result[key]=np.ascontiguousarray((m@ib)[:,:,:3,:],dtype='f')
    return result

def samples(tracks, count=9):
    return np.concatenate([seq[np.unique(np.linspace(0,len(seq)-1,count).round().astype(int))] for seq in tracks.values()])

def sparse4(field):
    """Four influences, CONTINUOUS in the field: subtract the fifth weight before dropping it.
    Plain top-4 makes neighbours swap their fourth bone, a jump that tears millimetre-size hero edges."""
    k=min(5,field.shape[1])
    top=np.argpartition(-field,k-1,axis=1)[:,:k]
    val=np.take_along_axis(field,top,1)
    order=np.argsort(-val,axis=1)
    top,val=np.take_along_axis(top,order,1),np.take_along_axis(val,order,1)
    if k==5:
        soft=val[:,:4]-val[:,4:5]
        flat=soft.sum(1)<1e-4
        soft[flat]=val[flat,:4]
        top,val=top[:,:4],soft
    val=np.maximum(val,0)
    return top,val

def evict_head_from_wing(q,J,W,e):
    """Raised wing joints sit next to the ear frills: head-labelled islands on the wing go back to the wing."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    headbone=np.array([n.startswith(HEAD_PREFIX) for n in names])
    wingbone=np.array([n.startswith('wing_') for n in names])
    lab=J[np.arange(len(q)),W.argmax(1)]
    head=headbone[lab]
    t=e[head[e].all(1)]
    comp=connected_components(coo_matrix((np.ones(len(t),'b'),(t[:,0],t[:,1])),(len(q),)*2),directed=False)[1]
    size=np.bincount(comp[head],minlength=comp.max()+1)
    lone=head&(comp!=size.argmax())
    # An island counts only where its rim is wing; separate teeth, lids or neck scales stay as they are.
    rim=np.zeros((2,len(size)))
    for a,b in ((e[:,0],e[:,1]),(e[:,1],e[:,0])):
        s=lone[a]&~head[b]
        np.add.at(rim,(wingbone[lab[b[s]]].astype(int),comp[a[s]]),1)
    lone&=(rim[1]>rim[0])[comp]
    source=np.flatnonzero(wingbone[lab])
    if lone.any():
        near=source[cKDTree(q[source]).query(q[lone])[1]]
        J[lone],W[lone]=J[near],W[near]
    lab=J[np.arange(len(q)),W.argmax(1)]
    stray=wingbone[lab][:,None]&headbone[J]
    W[stray]=0
    W/=W.sum(1,keepdims=True)
    print('wing vertices freed from head bones',int(lone.sum()),'partial',int(stray.any(1).sum()),flush=True)

def proxy_field(p,n):
    """Weights of the already solved game proxy, interpolated at the closest facing proxy surface point."""
    from scipy.spatial import cKDTree
    g,raw=read(out/f'{species}_game.glb')
    q,J,W,F=load_mesh(g,raw,0)
    a,b,c=[q[F[:,k]].astype(float) for k in range(3)]
    normal=np.cross(b-a,c-a)
    area=np.linalg.norm(normal,axis=1)
    keep=area>1e-14
    a,b,c,normal,F=a[keep],b[keep],c[keep],normal[keep]/area[keep,None],F[keep]
    tree=cKDTree((a+b+c)/3)
    joints=np.empty((len(p),4),np.uint16)
    weights=np.empty((len(p),4),'f')
    gap=np.empty(len(p),'f')
    for s in range(0,len(p),60000):
        x=p[s:s+60000].astype(float)
        rows=np.arange(len(x))
        near=tree.query(x,16)[1]
        A,B,C=a[near],b[near]-a[near],c[near]-a[near]
        d=x[:,None]-A
        bb,cc,bc=(B*B).sum(2),(C*C).sum(2),(B*C).sum(2)
        db,dc=(d*B).sum(2),(d*C).sum(2)
        den=bb*cc-bc*bc
        # ponytail: clipped barycentrics, not the exact closest point; adequate at proxy triangle size.
        u=np.clip((cc*db-bc*dc)/den,0,1)
        v=np.clip((bb*dc-bc*db)/den,0,1)
        over=np.maximum(1,u+v)
        u,v=u/over,v/over
        dist=np.linalg.norm(d-u[...,None]*B-v[...,None]*C,axis=2)
        cost=dist+.006*scale*(1-(normal[near]*n[s:s+60000,None]).sum(2))
        k=cost.argmin(1)
        t=near[rows,k]
        bary=np.stack([1-u[rows,k]-v[rows,k],u[rows,k],v[rows,k]],1)
        ji=J[F[t]].reshape(len(x),12)
        wi=(W[F[t]]*bary[:,:,None]).reshape(len(x),12)
        field=np.zeros((len(x),nb),'f')
        np.add.at(field,(rows[:,None],ji),wi)
        top,val=sparse4(field)
        joints[s:s+60000]=np.where(val>0,top,0)
        weights[s:s+60000]=val/val.sum(1,keepdims=True)
        gap[s:s+60000]=dist[rows,k]
    print('proxy field gap mm: median',round(float(np.median(gap)*1000),2),'max',round(float(gap.max()*1000),1),flush=True)
    return joints,weights

def rebind(p,j):
    """Map precursor labels to the split thorax, scapulae and locked paws of the adult skeleton."""
    for side in 'LR':
        a=idx['wing_root_'+side]
        region=(p[:,1]<H[a,1]+.018*scale)&(abs(p[:,0])<.1*scale)
        j[region[:,None]&(j==a)]=idx['wing_scapula_'+side]
    for k in [5,4]:
        j[(j==idx['spine_03'])&(p[:,2:3]>=H[idx[f'spine_0{k}'],2])]=idx[f'spine_0{k}']
    # Lock the pads to their respective foot frames. Preserve toe and claw IDs.
    for sign,side in [(1,'L'),(-1,'R')]:
        for front,foot,leg in [(True,'hand','forearm'),(False,'foot','shin')]:
            a=idx[foot+'_'+side]
            r=(p[:,0]*sign>0)&(p[:,1]<ground+.10*scale)&((p[:,2]>.28*scale)==front)
            for n in [leg,'upperarm' if front else 'thigh']:
                j[r[:,None]&(j==idx[n+'_'+side])]=a

def refine(p,j,w,f,tracks,hero=False,remap_ids=True,normals=None,fixed=None):
    # Source fields already contain geodesic labels, jaw split and wing_rule.
    if remap_ids:j=np.array([idx[n] for n in base.names],np.uint16)[j]
    if 'spine_05' in idx:rebind(p,j)      # adult skeleton only; relax_existing.py keeps the asset's own rig
    if hero and len(p)<100000:return j,w
    first,ids,e=weld(p,f)
    q,J,W=p[first],j[first],w[first]
    evict_head_from_wing(q,J,W,e)
    lab=J[np.arange(len(q)),W.argmax(1)]
    if normals is not None:
        # Solving millions of hero vertices edge by edge never converges; reuse the solved proxy.
        PJ,PW=proxy_field(q,normals[first])
        free=~fixed[first]
        J[free],W[free]=PJ[free],PW[free]
        lab=J[np.arange(len(q)),W.argmax(1)]
    mask=np.array([n.startswith(HEAD_PREFIX) for n in names],np.uint8)[lab]
    wing=np.array([n.startswith('wing_') for n in names],np.uint8)
    J,W=zero_wing(J,W,mask.astype(bool),names,lab)
    # Use the full pose envelope in the high-strain neighbourhood, then
    # relax with successive projections. No rest-length cutoff.
    ss=samples(tracks,6 if hero else 11)
    ratios,spikes,_=audit(q,J,W,e,ss)
    hot=ratios>1.72
    active=np.zeros(len(q),bool)
    active[e[hot]]=True
    active[spikes>.009*scale]=True
    for _ in range(3 if hero else 5):
        selected=active[e].any(1)
        active[e[selected]]=True
    local_edges=e[selected]
    print('bind',len(q),'unique, active edges',len(local_edges),'input max',round(float(ratios.max()),2),flush=True)
    call('project',q,J,W,len(local_edges),local_edges,nb,len(ss),ss,mask,wing,10 if hero else 18,2.30)
    # The residual solver is local. Relax one-ring displacement outliers
    # toward their own patch, then solve the few constrained borders deeply.
    if hero:
        call('propagate',len(q),q,J,W,len(e),e,nb,len(ss),ss,mask,wing,32)
    else:
        r,s,_=audit(q,J,W,e,ss)
        selected=np.flatnonzero(s>.008*scale)
        graph=np.concatenate([e,e[:,::-1]])
        focus=np.isin(graph[:,0],selected)
        a,b=graph[focus].T
        field=np.zeros((len(selected),nb),'f')
        row=np.searchsorted(selected,a)
        np.add.at(field,(row[:,None],J[b]),W[b])
        field/=np.maximum(1,field.sum(1,keepdims=True))
        field*=.72
        np.add.at(field,(np.arange(len(selected))[:,None],J[selected]),.28*W[selected])
        field[(mask[selected,None]*wing[None,:])>0]=0
        order=np.argsort(-field,axis=1)[:,:4]
        values=np.take_along_axis(field,order,axis=1)
        J[selected]=order
        W[selected]=values/values.sum(1,keepdims=True)
        call('propagate',len(q),q,J,W,len(e),e,nb,len(ss),ss,mask,wing,180)
        # Recheck the entire sampled timeline including stroke accelerations.
        all_keys=np.concatenate(list(tracks.values()))
        if len(q)>30000:
            call('propagate',len(q),q,J,W,len(e),e,nb,len(all_keys),all_keys,mask,wing,64)
    assert not np.any((W>0)&(wing[J]>0)&(mask[:,None]>0))
    assert np.allclose(W.sum(1),1,atol=1e-5)
    return J[ids],W[ids]

def audit(p,j,w,e,seq):
    r=np.zeros(len(e),'f')
    s=np.zeros(len(p),'f')
    y=np.zeros(len(seq),'f')
    call('audit',len(p),p,j,w,len(e),e,nb,len(seq),seq,r,s,y)
    return r,s,y-ground

def mesh_pose(p,j,w,m,position=True):
    q=np.empty_like(p)
    call('deform',len(p),p,j,w,m,q,int(position))
    return q

def add_rig(g,data,clips):
    # Preserve mesh node IDs indirectly by rebuilding the single scene.
    mesh_nodes=[o for o in g['nodes'] if 'mesh' in o]
    scene=g['nodes'][-1].copy()
    js=list(range(nb))
    nodes=[]
    for i,n in enumerate(names):
        node=dict(name=n,translation=local[i,:3,3].tolist(),rotation=quat(local[i,:3,:3]).tolist())
        children=np.flatnonzero(par==i).tolist()
        if children:node['children']=children
        nodes.append(node)
    scene['children']=[0]+list(range(nb,nb+len(mesh_nodes)))
    g['nodes']=nodes+mesh_nodes+[scene]
    g['scenes']=[dict(nodes=[len(g['nodes'])-1])]
    g['scene']=0
    sk=g['skins'][0]
    sk.update(joints=js,skeleton=0,inverseBindMatrices=add_acc(g,data,inv.transpose(0,2,1).reshape(nb,16).astype('f'),5126,'MAT4',target=None))
    g['animations']=[]
    for key,(t,q) in clips.items():
        tm=add_acc(g,data,np.arange(len(q),dtype='f')[:,None]/30,5126,'SCALAR',True,None)
        a=dict(name=key,channels=[],samplers=[],extras=dict(loop=key in loops,fps=30))
        if key in ('walk','run'):
            c=cfg[key]
            a['extras']['speed_mps']=scale*c['travel']/c['stance']*30/c['frames']
        for i in range(nb):
            for field,array,typ in [('rotation',q[:,i],'VEC4'),('translation',t[:,i],'VEC3')]:
                if field=='translation' and np.max(abs(array-local[i,:3,3]))<1e-7:continue
                out_id=add_acc(g,data,array,5126,typ,target=None)
                a['channels'].append(dict(sampler=len(a['samplers']),target=dict(node=i,path=field)))
                a['samplers'].append(dict(input=tm,output=out_id,interpolation='LINEAR'))
        g['animations'].append(a)

def repair_lod(p,j,w,ref):
    """Some v1 LOD3 meshes carry weights of unrelated body parts (jaw on the tail). The stretch gate cannot see
    it, because the wrong field is smooth. Take the weights of the nearest proxy vertex where they disagree."""
    P0,J0,W0=ref
    k=P0.shape[0]; near=cKDTree(P0).query(p,8)[1]
    def dense(J,W):
        D=np.zeros((len(J),int(max(j.max(),J0.max()))+1),'f')
        for c in range(4):np.add.at(D,(np.arange(len(J)),J[:,c]),W[:,c])
        return D
    A,B=dense(j,w),dense(J0,W0)
    dist=np.stack([.5*np.abs(A-B[near[:,c]]).sum(1) for c in range(8)],1)
    if dist[:,0].mean()<=.1:return j,w
    bad=dist.min(1)>.3
    print('LOD weights repaired from proxy',int(bad.sum()),'of',len(p),'mean distance',round(float(dist[:,0].mean()),3),flush=True)
    j,w=j.copy(),w.copy()
    j[bad],w[bad]=J0[near[bad,0]],W0[near[bad,0]]
    return j,w

def build(hero=False):
    tag='hero_rigged' if hero else 'game'
    path=f'{species}_{tag}.glb'
    g,b=read(base.OUT/path)
    assert [g['nodes'][k]['name'] for k in g['skins'][0]['joints']]==base.names
    data=bytearray(b)
    # Retire v1 channel accessors and their buffer views at the end of the BIN.
    # Geometry and images occupy the prefix, including all original UV islands.
    cut=min(s['input'] for a in g['animations'] for s in a['samplers'])
    bv=g['accessors'][cut]['bufferView']
    del data[g['bufferViews'][bv]['byteOffset']:]
    del g['accessors'][cut:]
    del g['bufferViews'][bv:]
    del b
    add_rig(g,data,bake())
    tracks=sample_tracks(g,data)
    mouth_report={}
    for mi,mesh in enumerate(g['meshes']):
        # Prebuilt multi-part sources leave unreferenced, unskinned meshes behind.
        if 'JOINTS_0' not in mesh['primitives'][0]['attributes']:continue
        p,j,w,f=load_mesh(g,data,mi)
        print(mesh['name'],len(f),'triangles',flush=True)
        assert j.dtype==np.uint16 and p.dtype==w.dtype==np.float32
        if not hero:
            if mi==0:proxy=(p.copy(),j.copy(),w.copy())
            else:j,w=repair_lod(p,j,w,proxy)
        attrs=mesh['primitives'][0]['attributes']
        line=base.CFG['mouth'].get('open',{}).get('line')
        mouth=normals=None
        fixed=np.zeros(len(p),bool)
        src=np.arange(len(p))
        if line and cfg.get('split_teeth',True) and not (hero and mi):
            # Teeth first: a tooth shared by both jaws cannot be relaxed, only separated.
            jaws=[i for i,n in enumerate(names) if n=='jaw' or n.startswith(('lip_lower','tongue'))]
            remap=np.array([idx[n] for n in base.names],np.uint16)
            source_p=p
            src,p,j,w,f,mouth=split(p,remap[j],w,f.copy(),jaws,idx['head'],idx['jaw'],line,scale)
            p,j,w,f=[np.ascontiguousarray(x) for x in (p,j.astype(np.uint16),w.astype('f'),f.astype('i'))]
            if len(p)==len(source_p) and len(f)*3==g['accessors'][mesh['primitives'][0]['indices']]['count']:p=source_p.copy()
            fixed=mouth.pop('fixed')
        if hero and mi==0:normals=acc(g,data,attrs['NORMAL'])[src]
        j,w=refine(p,j,w,f,tracks,hero,mouth is None,normals,fixed)
        swap={attrs['JOINTS_0']:j,attrs['WEIGHTS_0']:w}
        if mouth and mouth['added_vertices']:
            for name,i in attrs.items():
                if name not in ('JOINTS_0','WEIGHTS_0'):swap[i]=p if name=='POSITION' else acc(g,data,i)[src]
            i=mesh['primitives'][0]['indices']
            kind=acc(g,data,i).dtype
            assert len(p)<=np.iinfo(kind).max
            swap[i]=f.reshape(-1).astype(kind)
        if mouth:mouth_report[mesh['name']]=mouth
        data=replace(g,data,swap)
    write(out/path,g,data)
    jdump(mouth_report,qa/f'mouth_{tag}.json')
    jdump(bones,out/'skeleton.json')
    lines=['# Adult rig map','',
           f'{nb} joints (expect {nb+1} bones in Unreal Engine: {nb} joints + 1 FBX armature root node), glTF metres, +Y up, +Z forward, +X left. Root fixed at world origin.',
           'All actions are 30 Hz. Translation channels on limbs and wing girdles are required.','',
           '| Joint | Parent | Role |','|---|---|---|']
    lines.extend(f"| {b['name']} | {b['parent'] or '-'} | {b['kind']} |" for b in bones)
    (out/'rig_map.md').write_text('\n'.join(lines)+'\n')
    print('wrote',path,flush=True)

def refresh(hero=False):
    """Update animation on a previously adult-bound asset, preserving its skin."""
    path=out/f"{species}_{'hero_rigged' if hero else 'game'}.glb"
    g,raw=read(path)
    assert [g['nodes'][i]['name'] for i in g['skins'][0]['joints']] == names
    first=g['skins'][0]['inverseBindMatrices']
    v=g['accessors'][first]['bufferView']
    assert all(a['samplers'][0]['input']>first for a in g['animations'])
    cut=g['bufferViews'][v]['byteOffset']
    data=bytearray(memoryview(raw)[:cut])
    # Images can sit behind the rig data (delivery textures): carry their bytes across the cut.
    moved=[]
    for im in g.get('images',[]):
        view=g['bufferViews'][im['bufferView']]
        o,n=view.get('byteOffset',0),view['byteLength']
        if o+n>cut:moved.append((view,bytes(raw[o:o+n])))
    del raw
    del g['accessors'][first:]
    del g['bufferViews'][v:]
    for view,blob in moved:
        data.extend(b'\0'*(-len(data)%4))
        view['byteOffset']=len(data)
        data.extend(blob)
    add_rig(g,data,bake())
    write(path,g,data)

def ground_fit(margin=.0004):
    """Lift frames whose skinned proxy dips under the floor (claws, elbows, chin differ per species)."""
    path=out/'ground_lift.json'
    lifts=json.loads(path.read_text()) if path.exists() else {}
    g,data=read(out/f'{species}_game.glb')
    p,j,w,f=load_mesh(g,data,0)
    for key,seq in sample_tracks(g,data).items():
        low=np.array([mesh_pose(p,j,w,m)[:,1].min() for m in seq])-ground
        need=np.maximum(0,margin-low)
        if need.max()<=margin:continue
        assert need.max()<.03*scale,(key,'dips too deep for a lift, fix the pose',float(need.max()))
        # Widen then smooth, so the lift never pops and never undershoots the need.
        n=len(need)
        wrap=key in loops
        def at(a,k):return a[(k%(n-1)) if wrap else np.clip(k,0,n-1)]
        ks=np.arange(n)
        wide=np.max([at(need,ks+d) for d in range(-4,5)],0)
        smooth=np.mean([at(wide,ks+d) for d in range(-4,5)],0)
        if not wrap and key in ('takeoff','land'):smooth[-1 if key=='takeoff' else 0]=0
        lifts[key]=(np.array(lifts.get(key,np.zeros(n)))+smooth).tolist()
        print('ground lift',key,'mm',round(float(smooth.max()*1000),1),flush=True)
    jdump(lifts,path)
    refresh()

def verify():
    g,data=read(out/f'{species}_game.glb')
    tracks=sample_tracks(g,data)
    p,j,w,f=load_mesh(g,data,0)
    first,ids,e=weld(p,f)
    assert np.allclose(w,w[first][ids]) and np.array_equal(j,j[first][ids])
    q,J,W=p[first],j[first],w[first]
    rep={}
    for key,seq in tracks.items():
        r,s,y=audit(q,J,W,e,seq)
        bad=np.flatnonzero(r>3)
        worst=e[r.argmax()]
        peak=s.argmax()
        rep[key]=dict(frames=len(seq),edges=len(e),over3=len(bad),percent=float(100*len(bad)/len(e)),
                      maximum=float(r.max()),min_y=float(y.min()),max_floor=float(y.max()),
                      spike_max_mm=float(s.max()*1000),worst_edge=first[worst].tolist(),peak_vertex=int(first[peak]),
                      outliers=first[s>.014*scale].tolist())
        print(key,len(bad),round(float(r.max()),3),'ground',np.round([y.min(),y.max()],4),
              'spike mm',round(float(s.max()*1000),1),'at',q[peak].round(3),'edge',q[worst[0]].round(3),flush=True)
    jdump(rep,qa/'stretch.json')
    for side,eye in eyes.items():
        for part,lid in eye['lids'].items():
            if not 15<abs(lid['close_rotation_deg'])<110:
                print(f"EYE FIT BAD {side} {part}: lid travel {lid['close_rotation_deg']:.0f} deg, set eyes.{side}.ball in the precursor config and rebuild from 03_face_parts",flush=True)
    return g,data,tracks
