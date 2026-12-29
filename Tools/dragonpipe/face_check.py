import sys; sys.path.insert(0,'.')
import ortho
from mh_common import *
v=[dict(axis=a,target=[0,0.2,0.8],width=0.6,res=800,path=QA/f'face_head_{n}.png') for n,a in [('front',[0,0,1]),('q',[0.6,0.1,1])]]
ortho.render(WORK/'hero_face.glb', v)
