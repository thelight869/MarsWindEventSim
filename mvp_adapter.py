"""Optional static background. Select before constructing interpolation or ray caches."""
import numpy as np,json
from pathlib import Path
from src.aerosol import AerosolOptics
def load(folder=Path('outputs/mvp01')):
 folder=Path(folder)
 cam=json.loads((folder/'camera_config.json').read_text(encoding='utf-8-sig'))
 with np.load(folder/'background.npz') as b:
    rgb,hdr,depth,eye,basis=[b[k] for k in ('rgb','hdr','depth','eye','basis')]
 op=AerosolOptics(cam,cam['aerosol']);op.set_view(eye,basis)
 op.sky_background=hdr/np.float32(1.9925065)
 op.sky_mask=~np.isfinite(depth)
 op.radiance_scale=1.9925065
 op.radiance=op.tint*op.radiance_scale
 return rgb,hdr,depth,op
if __name__=='__main__':
 import mvp_rays as r
 folder=Path('outputs/mvp01')
 rgb,hdr,depth,op=load(folder)
 assert np.array_equal(r.op.eye,op.eye) and np.array_equal(r.op.basis,op.basis)
 assert r.op.tan_half_fov==op.tan_half_fov
 r.depth=depth;r.limit=np.where(np.isfinite(depth),depth,np.inf).ravel()
 mat=r.projection(.125)
 np.savez(folder/'ray.npz',ptr=mat.indptr,idx=mat.indices,val=mat.data)
 op.opacity=lambda *args:np.zeros_like(depth)
 display,linear=op.composite(rgb,hdr.copy(),depth,[1],None)
 assert np.allclose(linear,hdr,atol=2e-7)
 with np.load(folder/'surface.npz') as s:
    m=s['material']
    assert np.array_equal(m==0,~np.isfinite(depth))
    assert np.allclose(np.linalg.norm(s['normal'][m!=0],axis=-1),1,atol=.00001)
    print('depth range',depth.min(),depth[np.isfinite(depth)].max(),'boulder med',np.median(depth[m==2]))
 print('PASS',mat.shape,mat.nnz)
