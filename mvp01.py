import ctypes as C,sys,json,time
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from PIL import Image
from base98 import ground
from src.aerosol import linear_to_rgb
from src.events import srgb_to_linear
root=Path('outputs/mvp01')
ref=Path('outputs/volume92/gust_front')
old=np.load(ref/'background.npz');cam=np.ascontiguousarray(np.vstack([old['eye'],old['basis'].T]),dtype='f')
lib=C.CDLL(str(root/'trace.so'));ptr=lambda a:None if a is None else C.c_void_p(a.ctypes.data)
def asf(a):return np.ascontiguousarray(a,dtype=np.float32)
keep=[]
rng=np.random.default_rng(4217)
def mesh(id,v,f,attr=None,norm=None):
 v=asf(v);f=np.ascontiguousarray(f,dtype='u4')
 attr=asf(attr) if attr is not None else None
 norm=asf(norm) if norm is not None else None
 keep.append((v,f,attr,norm))
 print(id,v.shape,f.shape,flush=True)
 lib.add(ptr(v),ptr(f),ptr(attr),ptr(norm),len(v),len(f),id)
def land(x,y):
 a=asf(np.column_stack([x,y,ground(x,y)]))
 lib.land(ptr(a),len(a),1)
 return a
def norm(v):return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)
def terrain():
 d=np.geomspace(1.55,1100,1910)
 y=d-5.3
 span=d*1.035+np.minimum(2,d*.5)
 x=span[:,None]*np.linspace(-1,1,1780)[None,:]
 v=land(x.ravel(),np.broadcast_to(y[:,None],x.shape).ravel()).reshape(*x.shape,3)
 ny,nx=np.gradient(v,axis=(0,1))
 n=norm(np.cross(nx,ny))
 a=np.arange(len(v)*v.shape[1],dtype='u4').reshape(x.shape)[:-1,:-1].ravel()
 b=a+x.shape[1]
 f=np.vstack((np.stack((a,a+1,b),1),np.stack((b,a+1,b+1),1)))
 mesh(0,v.reshape(-1,3),f,None,n.reshape(-1,3))
def scan():
 from pxr import Usd,UsdGeom
 stage=Usd.Stage.Open('assets/mvp_scan_boulder/boulder_01_2k.usdc')
 m=next(UsdGeom.Mesh(p) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh))
 p=np.asarray(m.GetPointsAttr().Get(),float);f=np.asarray(m.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)
 uv=UsdGeom.PrimvarsAPI(m).GetPrimvar('st')
 tex=np.asarray(uv.ComputeFlattened())
 if len(tex)==len(p):tex=tex[f.ravel()]
 assert len(tex)==f.size
 shift=(p.min(0)+p.max(0))/2;shift[2]=p[:,2].min()
 p=(p-shift)*[1.4,1.25,1.3]/np.ptp(p,axis=0)
 a=np.deg2rad(26);p[:,:2]=p[:,:2]@np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
 p+=[.8,1.5,ground(.8,1.5)-.06]
 v=p[f];n=np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0])
 ns=np.zeros_like(p)
 for j in range(3):np.add.at(ns,f[:,j],n)
 mesh(1,v.reshape(-1,3),np.arange(f.size).reshape(-1,3),np.c_[tex,np.zeros(len(tex))],norm(ns)[f.ravel()])
def shape(count):
 # Spheroids cut by irregular joint planes, with a chipped perimeter
 vec=rng.normal(size=(count,3))
 vec=norm(vec)
 f=ConvexHull(vec).simplices.copy()
 planes=norm(rng.normal(size=(15,3)))
 planes=np.vstack([planes,np.eye(3),-np.eye(3)])
 rad=np.r_[rng.uniform(.68,1.05,15),np.ones(6)*.84]
 s=np.min(rad/np.maximum(.0001,vec@planes.T),axis=1)
 v=vec*s[:,None]*rng.uniform(.94,1.04,(count,1))
 v=v/(np.ptp(v,axis=0)*.5)
 return v,f
def scree():
 V=[];F=[];A=[];N=[];offset=0
 for count,rlo,rhi,near,far,nv in [(155000,.003,.019,1.8,9,10),(44000,.017,.065,2.2,20,24),(4900,.053,.16,3.35,32,60),(470,.12,.38,6.8,54,120),(180,.32,1.25,21,97,215),(520,.55,3,55,230,110)]:
    dis=rng.uniform(near,far,count)
    x=dis*rng.uniform(-1,1,count);y=dis-5.3
    xyz=asf(np.column_stack([x,y,np.zeros(count)]))
    lib.drop(ptr(xyz),count)
    assert np.isfinite(xyz).all()
    patch=np.empty(count,'f');lib.patches(ptr(xyz),ptr(patch),count)
    R=rlo*(rhi/rlo)**(rng.random(count)**1.9)
    valid=(rng.random(count)<np.clip(.24+.4*patch,.035,.91))&(((x-.8)/.78)**2+((y-1.5)/.68)**2>1.04)
    xyz=xyz[valid];R=R[valid]
    for chunk in np.array_split(rng.permutation(len(R)),min(55,len(R))):
        N.append(chunk);k=len(chunk);v,f=shape(nv)
        scale=R[chunk,None]*np.stack([np.ones(k),rng.uniform(.51,.98,k),rng.uniform(.25,.79,k)],1)
        c=xyz[chunk].copy()
        c[:,2]-=scale[:,2]*rng.uniform(.02,.46,k)
        an=rng.uniform(0,2*np.pi,k);tilt=rng.normal(.0,.18,k)
        xx,yy,zz=(v[None,:,:]*scale[:,None,:]).transpose(2,0,1)
        co=np.cos(an[:,None]);si=np.sin(an[:,None]);zz+=tilt[:,None]*xx
        q=np.stack([co*xx-si*yy,si*xx+co*yy,zz],-1)
        va=(q+c[:,None,:]).reshape(-1,3)
        ids=(f[None,:,:]+np.arange(k)[:,None,None]*nv).reshape(-1,3)
        shade=rng.choice([.18,.32,.58,.88,1.31],k,p=[.18,.24,.31,.21,.06])*rng.uniform(.7,1.28,k)
        alb=np.stack([.24*shade,.117*shade+.011,.073*shade+.014],axis=-1)
        # Winding for GLB export and normal consistency
        sides=q[:,f,:]
        bad=(np.cross(sides[:,:,1]-sides[:,:,0],sides[:,:,2]-sides[:,:,0])*sides[:,:,0]).sum(-1).ravel()<0
        ids[bad]=ids[bad,::-1]
        V.append(asf(va));F.append((ids+offset).astype('u4'));A.append(asf(np.repeat(alb,nv,axis=0)))
        offset+=len(va)
 print("gravel",sum(len(x) for x in N),flush=True)
 mesh(2,np.vstack(V),np.vstack(F),np.vstack(A))
def render(W,s,ao,name):
 H=W*9//16;out=np.empty((H,W,8),'f')
 t=time.time();lib.render(ptr(out),W,H,s,ao,ptr(cam))
 print(name,'sec',time.time()-t,np.unique(out[:,:,7],return_counts=True),flush=True)
 linear=out[:,:,:3];depth=out[:,:,3]
 assert np.isfinite(linear).all() and (depth>0).all()
 rgb=linear_to_rgb(np.clip(linear,0,1))
 Image.fromarray(rgb).save(root/(name+'.png'))
 if W==640:
    np.savez_compressed(root/(name+'.npz'),rgb=rgb,hdr=linear*np.float32(1.9925065),depth=depth,eye=old['eye'],basis=old['basis'])
    np.savez_compressed(root/'surface.npz',normal=out[:,:,4:7],material=out[:,:,7].astype('u1'))
if __name__=='__main__':
 tex=asf(srgb_to_linear(np.asarray(Image.open('assets/mvp_scan_boulder/rock_dark_diffuse.jpg').convert('RGB'))))
 lib.init(ptr(tex),tex.shape[1],tex.shape[0])
 terrain();lib.commit();scree();scan();lib.commit()
 render(640,8,4,'preview')
 if 'final' in sys.argv:
    render(640,64,8,'background')
    render(1920,16,6,'mvp-hd')
