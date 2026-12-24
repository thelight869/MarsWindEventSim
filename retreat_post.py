from grain_common import *
from src.aerosol import linear_to_rgb,srgb_to_linear
d=Path('outputs/retreat01')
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
ids=np.stack([np.r_[clock(False)[2][k*12:k*12+12],clock(True)[2][k*50:k*50+50]] for k in range(200)])
import ctypes as ct
old=Path('outputs/sgs02');control=d
lib=ct.CDLL(str(root/'grain.so'))
ptr=ct.c_void_p
lib.step.argtypes=[ct.c_int,ptr,ptr,ptr,ct.c_float,ptr,ct.c_int,ptr]
terrain=np.load('outputs/mvpstorm/ground.npz')
bed,floor,depth=[np.ascontiguousarray(u,'f') for u in (terrain['solid'],terrain['floor'],a.depth)]
dots=np.empty(300000,dtype=[('i','i'),('z','f'),('cover','f'),('shade','f')])
stats=np.empty(5,'i')
# Ray endpoint for homogeneous fractional optical path approximation.
end=np.where(dirs>0,[40,30,10],[-40,-10,-2])
limit=np.minimum(depth,((end-op.eye)/dirs).min(2)).astype('f').ravel()
assert limit.min()>0
j=0
for j in range(19201):
    count=lib.step(j,bed.ctypes.data,floor.ctypes.data,depth.ctypes.data,320/op.tan_half_fov,dots.ctypes.data,len(dots),stats.ctypes.data)
    assert count>=0
prior=np.loadtxt(root/'grain/counts.csv',delimiter=',',skiprows=1)
assert np.array_equal(stats,prior[300,1:6])
print('grain state counters match',stats)
j=19201
with open(d/'counts.csv','x') as f:
 print('tick,born,live,rest,exit,bounce,fragments,strong,transmission',file=f)
 for line in prior[:301]:print(*line,sep=',',file=f)
 for i in range(301,601):
    path=old if i<=300 else control
    p=path/'240'/f'{i:03}.npy';waitfile(p)
    tau,direct,multiple=np.load(p).transpose(1,0,2,3)
    alpha=-np.expm1(-tau)
    source=.36*alpha+.92*phase*direct+multiple
    lum=(1-alpha)*bggray+dustgray*source
    for n in range(len(tau)):
        count=lib.step(j,bed.ctypes.data,floor.ctypes.data,depth.ctypes.data,320/op.tan_half_fov,dots.ctypes.data,len(dots),stats.ctypes.data)
        assert count>=0 and stats[0]==sum(stats[1:4])
        k=j//192
        if k<200:
            if j%192==0 or j==19201:block=np.empty((62,360,640,3),'u1')
            ix=np.flatnonzero(ids[k]==j)
        else:ix=[]
        if len(ix):pic=bg*(1-alpha[n,:,:,None])+op.tint*source[n,:,:,None]
        if count:
            q=dots[:count];l=q['i']
            # Approximate per-grain incoming light using path-average scattering.
            trans=np.exp(-tau[n].ravel()[l]*(q['z']/limit[l]))
            amb=source[n].ravel()[l]/np.maximum(1e-7,alpha[n].ravel()[l])
            val=trans*q['shade']+(1-trans)*amb
            area=np.clip(q['cover'],0,1)
            # order-independent subpixel occupancy with bounded total coverage
            L,inv=np.unique(l,return_inverse=True)
            cov=np.bincount(inv,area).astype('f')
            flux=np.bincount(inv,area*val).astype('f')/np.maximum(1,cov)
            cov=np.minimum(1,cov)
            z=lum[n].ravel()
            z[L]=(1-cov)*z[L]+dustgray*flux
            if len(ix):
                rgb=pic.reshape(-1,3)
                rgb[L]=(1-cov[:,None])*rgb[L]+op.tint*flux[:,None]
        if len(ix):
            gray=(pic@weights)[...,None]
            block[ix]=linear_to_rgb((gray+op.saturation*(pic-gray))*op.exposure)
        if k<200 and j%192==191:np.save(d/'rgb'/f'{k}.npy',block)
        if j%64==0:print(j,*stats,count,int((cov>.1).sum()) if count else 0,np.exp(-tau[n]).mean(),sep=',',file=f,flush=True)
        j+=1
    assert lum.min()>0 and lum.dtype==np.float32
    np.save(d/'next.npy',lum);(d/'next.npy').replace(d/f'g{i:03}.npy')
    if i%15==0:print(i,j,stats,flush=True)
assert j==38401
