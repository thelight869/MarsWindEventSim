from analyze96 import *
from src.volume import DustVolume
from scipy.sparse import csr_matrix
from src.events import event_image
import sys
root=Path('outputs/event97')
a=np.load(d/'volume'/'000000.npz')
lo=a['lower']
y,x=np.mgrid[:360,:640]
sl=np.s_[:,:]
f=320/op.tan_half_fov
rays=np.stack(((x+.5-320)/f,(180-y-.5)/f,np.ones_like(x)),axis=-1).reshape(-1,3)@op.basis.T
limit=np.where(np.isfinite(depth[sl])&(depth[sl]>0),depth[sl],np.inf).ravel()
def matrix():
 for start in range(0,len(rays),512):
    r=rays[start:start+512]
    lengths=[(lo[j]+np.arange(n+1)*h-op.eye[j])/r[:,j,None] for j,n in enumerate(size)]
    bounds=np.sort(np.column_stack([np.zeros(len(r)),*lengths]),axis=1)
    bounds=np.minimum(bounds,limit[start:start+len(r),None])
    dx=np.diff(bounds,axis=1)
    mid=bounds[:,:-1]+dx/2
    ijk=np.floor((op.eye-lo+mid[:,:,None]*r[:,None,:])/h).astype(int)
    mask=(dx>0)&(mid>0)&((ijk>=0)&(ijk<size)).all(-1)
    ii,jj=np.where(mask)
    yield ii+start,np.ravel_multi_index(ijk[ii,jj].T,size),dx[ii,jj]*np.linalg.norm(r[ii],axis=1)

def projection(cell):
 global size,h
 h=cell;size=(np.array([80,40,12])/h).astype(int)
 ix,iy,v=[np.concatenate(q) for q in zip(*matrix())]
 mat=csr_matrix((v.astype('f'),(ix,iy)),shape=(len(rays),np.prod(size)))
 ends=np.where(rays>0,lo+size*h,lo)
 expected=np.minimum(limit,((ends-op.eye)/rays).min(1))*np.linalg.norm(rays,axis=1)
 assert np.allclose(np.asarray(mat.sum(1)).ravel(),expected,atol=1e-4)
 print('rays verified',h,mat.nnz,flush=True)
 return mat
def grid(tag,i):
 p=root/tag/f'{i:03d}.npy'
 for _ in range(3600):
    if p.exists():return np.load(p)
    time.sleep(1)
 raise TimeoutError(p)
def remainder():
    v=DustVolume.__new__(DustVolume)
    v.fold=0;v.cfg={'stride':2};v.ray_cache=None;v.lo=lo;v.h=.5
    rem=root/'fixed';rem.mkdir(exist_ok=True)
    for i in range(301):
        v.c=grid('ref',i)
        if i%3==0:
            saved=np.load(d/'volume'/f'{i:06d}.npz')['extinction']
            np.testing.assert_allclose(v.c,saved,rtol=1e-5,atol=1e-6)
        orig=v.integrate(op,depth)
        tau=np.load(folder('92r')/'optical_depth'/f'{i:06d}.npy').astype('f')
        u=tau-.442*orig
        assert u.min()>-.005
        np.save(rem/f'{i:03d}.npy',u)
    print('verified 101 reference fields',flush=True)
def render(tag):
    name={'ref':'97ref','coarse':'97coarse','fine':'97fine','avg':'97avg'}[tag]
    target=folder(name)
    for sub in ['optical_depth','preview_frames']:(target/sub).mkdir(exist_ok=True,parents=True)
    mat=projection({'ref':.5,'coarse':1.,'fine':.25,'avg':.5}[tag])
    sensor=EvisSensor(.24)
    raw=[];diag=[];statsrows=[]
    for i in range(301):
        c=grid('fine' if tag=='avg' else tag,i)
        if tag=='avg':
            mass=c.sum(dtype=float)
            c=c.reshape(160,2,80,2,24,2).mean(axis=(1,3,5))
            assert np.isclose(c.sum(dtype=float)*8,mass,rtol=1e-6)
        local=(mat@c.ravel()).reshape(depth.shape)
        tau=np.maximum(0,grid('fixed',i)+.442*local)
        op.opacity=lambda *args:-np.expm1(-tau)
        pic,linear=op.composite(rgb,hdr.copy(),depth,[1],None)
        e=sensor.sample(linear,round(i*1e6/30));raw.append(e)
        diag.append([i,np.mean(-np.expm1(-tau[op.sky_mask])),local.mean(),len(e)])
        m=np.zeros((194,346),'uint8')
        m[(e['y']*194./360).astype(int),(e['x']*346./640).astype(int)]=1
        g=np.log(linear@np.array([.2126,.7152,.0722],'f')+1e-5)
        if i:
            diff=g-old
            statsrows.append([i,*mask(m),*stats(diff),*stats(local-last)])
        old=g;last=local
        np.save(target/'optical_depth'/f'{i:06d}.npy',tau.astype('f2'))
        canvas=Image.new('RGB',(1280,391));canvas.paste(Image.fromarray(pic),(0,31))
        canvas.paste(Image.fromarray(event_image(e,(360,640))),(640,31))
        canvas.save(target/'preview_frames'/f'{i:06d}.png',compress_level=1)
        if i%60==0:print(tag,i,len(e),flush=True)
    events=np.concatenate(raw)
    np.savez_compressed(target/'events.npz',**{k:events[k] for k in 'xytp'})
    save97=lambda p,head,b:np.savetxt(target/p,b,delimiter=',',header=head,comments='')
    save97('replay.csv','frame,sky_mean_opacity,local_mean_tau,events',diag)
    save97('metrics.csv','frame,active,isolated,largest,rho,hf,std,tau_rho,tau_hf,tau_std',statsrows)
if __name__=='__main__':
 for tag in sys.argv[1:]:
    if tag=='fixed':remainder()
    else:render(tag)
