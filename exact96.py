from analyze96 import *
from scipy.sparse import csr_matrix
# Independent exact per-voxel path lengths. Fixed 320x64 sky strip.
sl=np.s_[40:104,160:480]
a=np.load(d/'volume'/'000000.npz')
lo=a['lower'];size=np.array(a['extinction'].shape);h=float(a['cell'])
y,x=np.mgrid[40:104,160:480]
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
ix,iy,v=[np.concatenate(q) for q in zip(*matrix())]
mat=csr_matrix((v,(ix,iy)),shape=(len(rays),np.prod(size)))
print('paths',mat.nnz,mat.sum(1).min(),mat.sum(1).max(),flush=True)
rng=np.random.default_rng(42);rows=[]
for i in range(0,301,3):
 c=volume('92',i)[0].ravel()
 exact=(mat@c).reshape(y.shape)
 if i:
    dc=c-prev
    for label,z in [('exact',exact-last),('shuffle',(mat@rng.permutation(dc)).reshape(y.shape))]:
        rows.append([i,label,*stats(z)])
 prev=c;last=exact
save('exact','frame group rho hf std',rows)
for label in ['exact','shuffle']:
 print(label,np.median([r[2:] for r in rows if r[0]>60 and r[1]==label],0))
