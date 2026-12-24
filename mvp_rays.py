# Same ray integration geometry as render97, standalone for the static prototype.
from mvp_adapter import *
from scipy.sparse import csr_matrix
folder=Path('outputs/volume92/gust_front')
old=np.load(folder/'background.npz')
cam=json.loads((folder/'camera_config.json').read_text(encoding='utf-8-sig'))
op=AerosolOptics(cam,cam['aerosol']);op.set_view(old['eye'],old['basis'])
depth=old['depth'];lo=np.array([-40.,-10.,-2.])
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
