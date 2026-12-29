"""Deterministic textured orthographic triangle renderer for landmark and face QA.
Axes, target and width are in the same glTF frame as the contour solver.
"""
import io
import numpy as np
from numba import njit
from PIL import Image
from mh_common import acc, read, WORK, QA, CFG, SRC
Image.MAX_IMAGE_PIXELS = None

@njit
def raster(xyz, faces, uv, colors, normals, tex, textured, lit, pixels, depth):
    h, w = depth.shape
    for tri in faces:
        i, j, k = tri
        x, y, z = xyz[i]
        dx, dy, dz = xyz[j] - xyz[i]
        ex, ey, ez = xyz[k] - xyz[i]
        det = dx * ey - dy * ex
        if abs(det) < 1e-8:
            continue
        for v in range(max(0, int(np.ceil(min(y,y+dy,y+ey)))), min(h, int(max(y,y+dy,y+ey))+1)):
            for u in range(max(0, int(np.ceil(min(x,x+dx,x+ex)))), min(w, int(max(x,x+dx,x+ex))+1)):
                b = ((u-x)*ey - (v-y)*ex)/det
                c = (dx*(v-y) - dy*(u-x))/det
                a = 1-b-c
                d = z + b*dz + c*ez
                if a < 0 or b < 0 or c < 0 or d <= depth[v,u]:
                    continue
                depth[v,u] = d
                if textured:
                    s = int(((a*uv[i,0]+b*uv[j,0]+c*uv[k,0])%1)*tex.shape[1])
                    t = int(((a*uv[i,1]+b*uv[j,1]+c*uv[k,1])%1)*tex.shape[0])
                light = .65 + .35 * max(0.,a*normals[i]+b*normals[j]+c*normals[k]) if lit else 1.
                for ch in range(3):
                    rgb = tex[t,s,ch] if textured else 255*(max(0.,a*colors[i,ch]+b*colors[j,ch]+c*colors[k,ch])**(1/2.2))
                    pixels[v,u,ch] = min(255., rgb*light)

def basis(axis):
    forward = np.array(axis,dtype=float)
    forward /= np.linalg.norm(forward)
    up = np.array([0.,1.,0.]) if abs(forward[1]) < .999 else np.array([0.,0.,1.])
    up -= (up @ forward)*forward
    up /= np.linalg.norm(up)
    right = np.cross(up, forward)
    return right,up,forward

def render(path, views):
    g,b = read(path)
    geometry = []
    for node in g['nodes']:
        if 'mesh' not in node:
            continue
        for pr in g['meshes'][node['mesh']]['primitives']:
            at = pr['attributes']
            p = acc(g,b,at['POSITION']) + np.array(node.get('translation',[0,0,0]))
            normals = acc(g,b,at['NORMAL'])
            faces = acc(g,b,pr['indices']).reshape(-1,3)
            mat = g['materials'][pr['material']]['pbrMetallicRoughness']
            textured = 'baseColorTexture' in mat
            tex = np.zeros((1,1,3),np.uint8)
            if textured:
                vi=g['images'][g['textures'][mat['baseColorTexture']['index']]['source']]['bufferView']
                view=g['bufferViews'][vi]; start=view.get('byteOffset',0)
                tex=np.asarray(Image.open(io.BytesIO(b[start:start+view['byteLength']])).convert('RGB'))
            uv = acc(g,b,at['TEXCOORD_0']) if textured else np.zeros((1,2),np.float32)
            colors = acc(g,b,at['COLOR_0']) if 'COLOR_0' in at else np.ones((1 if textured else len(p),4),np.float32)
            geometry.append((node.get('name','Body'),p,normals,faces,uv,colors,tex,textured))
    for view in views:
        res = view.get('res',800)
        pixels=np.full((res,res,3),218,np.uint8)
        depth=np.full((res,res),-np.inf,np.float32)
        right,up,axis = basis(view['axis'])
        frame=np.stack([right,-up,axis],axis=1)
        scale=res/view['width']
        for name,p,n,f,uv,col,tex,tx in geometry:
            if view.get('only') and not name.startswith(tuple(view['only'])):
                continue
            xyz=(p-view['target'])@frame
            xyz[:,:2]=xyz[:,:2]*scale+res/2
            light=(axis+.38*up-.25*right);light/=np.linalg.norm(light)
            raster(xyz,f,uv,col,n@light,tex,tx,view.get('lit',True),pixels,depth)
        Image.fromarray(pixels).save(view['path'])
        if view.get('depth'):
            np.save(view['depth'],depth)

def body_views():
    return [dict(axis=d,target=[0,0,0],width=CFG['body_width'],res=1000,path=WORK/'probe'/f'body_{v}.png') for v,d in [('front',[0,0,1]),('side',[1,0,0]),('top',[0,1,0])]]

def eye_views():
    return [dict(axis=e['axis'],target=e['target'],width=e['width'],res=e['res'],path=WORK/'probe'/f'eye_{s}.png',lit=False) for s,e in CFG['eyes'].items()]

def face_views(prefix='face'):
    views=[dict(axis=e['axis'],target=e['target'],width=.3,path=QA/f'{prefix}_eye_{s}.png') for s,e in CFG['eyes'].items()]
    target=CFG['mouth']['target']
    for name,axis in [('front',[0,0,1]),('three_quarter',[.7,-.08,1]),('interior',[.4,.28,1])]:
        view=dict(axis=axis,target=target,width=.3,path=QA/f'{prefix}_mouth_{name}.png')
        if name=='interior':
            view['only']=['Gum','Tooth','Tongue','Mouth_']
        views.append(view)
    return views


if __name__ == '__main__':
    import sys
    if sys.argv[1:2] == ['--probe']:       # ortho.py --probe : eye + body probes of the source into WORK/probe
        (WORK / 'probe').mkdir(exist_ok=True); render(SRC, eye_views() + body_views()); sys.exit(0)
    # usage: ortho.py <glb> <prefix>  -> close-ups of both eyes and the mouth (QA)
    render(sys.argv[1], face_views(sys.argv[2] if len(sys.argv) > 2 else 'face'))
