"""Independent checks on files on disk. Run after both GLBs are built."""
from pipeline import *
from render import sheet, views, png_read

def view_bytes(g,b,i):
    v=g['bufferViews'][i]
    s=v.get('byteOffset',0)
    return memoryview(b)[s:s+v['byteLength']]

def identity(tag):
    fn=f'{species}_{tag}.glb'
    a,x=read(base.OUT/fn)
    g,b=read(out/fn)
    assert a['meshes']==g['meshes'] and a['materials']==g['materials']
    counts=[]
    cut=[]
    for mesh in g['meshes']:
        for pr in mesh['primitives']:
            if 'JOINTS_0' not in pr['attributes']:continue      # unreferenced source part
            counts.append(g['accessors'][pr['indices']]['count']//3)
            for field,i in {**pr['attributes'],'indices':pr['indices']}.items():
                if field in ('JOINTS_0','WEIGHTS_0'):continue
                if a['accessors'][i]['count']!=g['accessors'][i]['count']:
                    # Teeth separated by mouth.py: vertices are only appended, never moved.
                    if field!='indices':
                        old,new=acc(a,x,i),acc(g,b,i)
                        assert len(new)>len(old) and np.array_equal(new[:len(old)],old),field
                    cut.append(mesh['name'])
                    continue
                if cut and cut[-1]==mesh['name'] and field=='indices':continue
                assert a['accessors'][i]==g['accessors'][i]
                v=g['accessors'][i]['bufferView']
                assert view_bytes(a,x,v)==view_bytes(g,b,v)
            j,w=[acc(g,b,pr['attributes'][n]) for n in ('JOINTS_0','WEIGHTS_0')]
            assert w.shape[1]==4 and w.min()>=0 and np.allclose(w.sum(1),1,atol=2e-6) and j.max()<nb
    assert a['images']==g['images']
    textures=[]
    for im in g['images']:
        i=im['bufferView']
        raw=view_bytes(g,b,i)
        assert raw==view_bytes(a,x,i)
        if raw[:4]==b'\x89PNG':textures.append(struct.unpack('>II',raw[16:24]))
    if tag=='game':
        assert counts[0]<=80000 and len(counts)==4 and textures==[(4096,4096)]*3
    print(tag,counts,textures,flush=True)
    return dict(triangles=counts,images_identical=len(g['images']),png_sizes=textures,geometry_identical=not cut,teeth_separated=sorted(set(cut)),
                max_influences=4),sample_tracks(g,b)

def test_motion(tracks):
    g,b=read(out/f'{species}_game.glb')
    p,j,w,f=load_mesh(g,b,0)
    report={}
    for key in ('walk','run'):
        c=cfg[key]
        seq=tracks[key]
        speed=scale*c['travel']/c['stance']*30/c['frames']
        rep=dict(mps=speed,paws={})
        for side in 'LR':
            for front in (True,False):
                mask=(p[:,1]<ground+.009*scale)&((p[:,0]>0)==(side=='L'))&((p[:,2]>.28*scale)==front)
                a=p[mask]
                q=np.stack([mesh_pose(a,j[mask],w[mask],m) for m in seq])
                t=(np.linspace(0,1,len(q))+(.5 if front!=(side=='L') else 0))%1
                support=t<c['stance']
                z=q[support,:,2]+t[support,None]*speed*c['frames']/30
                rep['paws'][('front_' if front else 'hind_')+side]=dict(
                    samples=len(a),vertical_mm=float((q[:,:,1].min(1).max()-ground)*1000),
                    stance_z_range_mm=float(np.ptp(z,axis=0).max()*1000),
                    stance_x_range_mm=float(np.ptp(q[support,:,0],axis=0).max()*1000))
        report[key]=rep
    for key in loops:assert np.allclose(tracks[key][0],tracks[key][-1],atol=2e-6)
    for a,b in [('takeoff','glide'),('glide','land')]:
        assert np.allclose(tracks[a][-1],tracks[b][0],atol=2e-6)
    print('support',report,flush=True)
    return report

def detail(tracks):
    g,b=read(out/f'{species}_game.glb')
    p,j,w,f=load_mesh(g,b,0)
    attrs=g['meshes'][0]['primitives'][0]['attributes']
    uv,n=[acc(g,b,attrs[k]) for k in ('TEXCOORD_0','NORMAL')]
    tex=png_read(view_bytes(g,b,g['images'][0]['bufferView']))
    first,ids,e=weld(p,f)
    rep=json.loads((qa/'stretch.json').read_text())
    items=[]
    centers=[]
    for key in ['walk','sleep','land','wing_flap_loop']:
        i=rep[key]['peak_vertex']
        near=np.unique(e[(e==ids[i]).any(1)])
        near=first[near[near!=ids[i]]]
        group=np.r_[i,near]
        pts=np.stack([mesh_pose(p[group],j[group],w[group],m) for m in tracks[key]])
        frame=np.linalg.norm(pts[:,0]-pts[:,1:].mean(1),axis=1).argmax()
        m=tracks[key][frame]
        q=mesh_pose(p,j,w,m)
        centers.append(q[i])
        items.append((q,mesh_pose(n,j,w,m,False),f,uv,None))
        print('review',key,'frame',frame,'vertex',i,'degree',len(near),flush=True)
    sheet('outlier_review',[(v,items,centers,.34*scale) for v in (views[0]@ry(-70),views[0]@ry(75),views[2])],(360,280),tex)

def main():
    hero,h=identity('hero_rigged')
    game,t=identity('game')
    assert h.keys()==t.keys()==frames.keys()
    for key in frames:assert np.array_equal(h[key],t[key])
    support=test_motion(t)
    detail(t)
    report=dict(hero=hero,game=game,motion=support,identical_animation=True,loop_endpoints=True,flight_transitions=True)
    jdump(report,qa/'proof.json')
    metrics=json.loads((qa/'stretch.json').read_text())
    assert metrics.keys()==frames.keys()
    assert all(r['percent']<.1 and r['maximum']<5 and r['min_y']>=0 for r in metrics.values())
    print('Geometry, maps, animation, stretch and floor checks passed')

if __name__=='__main__':main()
