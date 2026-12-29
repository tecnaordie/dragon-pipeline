"""Depth-test original hero skin, articulated lids, eye colour and teeth in one draw."""
import tempfile
from pathlib import Path

import numpy as np

from render import (HERE, H, acc, base, idx, load_mesh, mesh_pose, oblique, out,
                    read, sample_tracks, scale, sheet, species, views)


def linear_to_srgb(rgb):
    return 255*np.where(rgb<=.0031308,12.92*rgb,1.055*np.maximum(rgb,0)**(1/2.4)-.055)


def render_face():
    g,data=read(out/f'{species}_hero_rigged.glb')
    tracks=sample_tracks(g,data)
    material=g['materials'][0]['pbrMetallicRoughness']
    im=g['images'][g['textures'][material['baseColorTexture']['index']]['source']]
    v=g['bufferViews'][im['bufferView']]
    start=v.get('byteOffset',0)
    raw_img = bytes(memoryview(data)[start:start+v['byteLength']])
    try:
        import OpenImageIO as oiio
        with tempfile.TemporaryDirectory(dir=HERE) as scratch:
            path=Path(scratch)/('body.jpg' if im['mimeType']=='image/jpeg' else 'body.png')
            path.write_bytes(raw_img)
            reader=oiio.ImageInput.open(str(path))
            try:
                tex=reader.read_image(format=oiio.UINT8)
            finally:
                reader.close()
    except ImportError:
        import io
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        tex = np.asarray(Image.open(io.BytesIO(raw_img)).convert('RGB'), dtype=np.uint8)
    pieces=[]
    triangles=[]
    offset=0
    for i,mesh in enumerate(g['meshes']):
        p,j,w,f=load_mesh(g,data,i)
        attrs=mesh['primitives'][0]['attributes']
        if i==0:
            # Keep the entire skull, its mane and the surrounding neck.
            keep=np.linalg.norm(p-H[idx['head']],axis=1)<.47*scale
            f=f[keep[f].any(axis=1)]
        vertices,tri=np.unique(f,return_inverse=True)
        n=acc(g,data,attrs['NORMAL'])[vertices]
        if 'COLOR_0' in attrs:
            color=acc(g,data,attrs['COLOR_0'])[vertices,:3]
            if color.dtype.kind=='u':
                color=color.astype('f')/np.iinfo(color.dtype).max
            color=linear_to_srgb(color)
        else:
            uv=acc(g,data,attrs['TEXCOORD_0'])[vertices]%1
            color=tex[(uv[:,1]*tex.shape[0]).astype(int),(uv[:,0]*tex.shape[1]).astype(int),:3]
        pieces.append((p[vertices],j[vertices],w[vertices],n,color))
        triangles.append(tri.reshape(-1,3)+offset)
        offset+=len(vertices)
    p,j,w,n,color=[np.ascontiguousarray(np.concatenate(x)) for x in zip(*pieces)]
    faces=np.ascontiguousarray(np.concatenate(triangles),dtype='i')
    uv=np.zeros((len(p),2),'f')
    color=color.astype('f')
    flat=np.zeros((1,1,3),'B')
    for name,frames in [('blink',[0,2,4,6,7,9,11,14]),('roar',[0,10,21,31,41,51,62,72])]:
        items=[]
        centers=[]
        for frame in frames:
            m=tracks[name][frame]
            items.append((mesh_pose(p,j,w,m),mesh_pose(n,j,w,m,False),faces,uv,color))
            centers.append(m[idx['head']]@np.r_[H[idx['head']]+[0,-.009*scale,.155*scale],1])
        sheet('hero_face_'+name,[(v,items,centers,.345*scale) for v in (oblique,views[1])],
              (246,226),flat,frames)
