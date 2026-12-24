from th01common import *
from src.aerosol import linear_to_rgb,srgb_to_linear
d=Path('outputs/sgs01')
op=a.op
bg=srgb_to_linear(a.rgb)
bg[op.sky_mask]=op.sky_background[op.sky_mask]
weights=np.array([.2126,.7152,.0722],'f')
sun=np.array([-.81,-.39,.56]);sun/=np.linalg.norm(sun)
dirs=np.stack([(x+.5-320)*op.tan_half_fov/320,(179.5-y)*op.tan_half_fov/320,np.ones_like(x)],-1)@op.basis.T
mu=dirs@sun/np.linalg.norm(dirs,axis=-1)
g=.35
phase=((1-g*g)/(1+g*g-2*g*mu)**1.5).astype('f')
bggray=a.hdr@weights
dustgray=op.radiance@weights
ids=np.stack([np.r_[clock(False)[2][k*12:k*12+12],clock(True)[2][k*50:k*50+50]] for k in range(100)])
j=0
with open(d/'check.csv','w') as f:
 for i in range(301):
    p=d/'240'/f'{i:03}.npy';waitfile(p)
    tau,direct,multiple=np.load(p).transpose(1,0,2,3)
    orig=np.load(Path("outputs/light02/240")/p.name,mmap_mode="r")[:,0]
    err=np.abs(tau-orig).max()
    alpha=-np.expm1(-tau)
    print(i,err,direct.min(),(direct-alpha).max(),multiple.mean(),multiple.max(),file=f,flush=True)
    assert multiple.min()>=0 and (multiple-.805*alpha).max()<.0001 and np.isfinite(err) and direct.min()>=0 and (direct-alpha).max()<.0001
    source=.36*alpha+.92*phase*direct+multiple
    lum=(1-alpha)*bggray+dustgray*source
    assert lum.min()>0
    for n in range(len(tau)):
        k=j//192
        if k<100:
            if j%192==0:block=np.empty((62,360,640,3),'u1')
            ix=np.flatnonzero(ids[k]==j)
            if ix.size:
                pic=bg*(1-alpha[n,:,:,None])+op.tint*source[n,:,:,None]
                gray=(pic@weights)[...,None]
                block[ix]=linear_to_rgb((gray+op.saturation*(pic-gray))*op.exposure)
            if j%192==191:np.save(d/'rgb'/f'{k}.npy',block)
        j+=1
    np.save(d/'next.npy',lum);(d/'next.npy').replace(d/f'g{i:03}.npy')
    if i%15==0:print(i,j,flush=True)
assert j==19201
