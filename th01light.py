from pathlib import Path
import numpy as np,mvp_adapter
src=Path('outputs/mvpstorm/240');d=Path('outputs/th01')
rgb,hdr,depth,op=mvp_adapter.load()
op.opacity=lambda *args:np.zeros_like(depth,dtype='f')
_,background=op.composite(rgb,hdr.copy(),depth,[1],None)
base=np.genfromtxt(src/'denseLight1920.csv',names=True,delimiter=',')
j=0
for i in range(301):
 p=d/f'g{i:03}.npy'
 data=np.load(src/f'{i:03}.npy')
 gs=[]
 for tau in data:
    alpha=-np.expm1(-tau);op.opacity=lambda *args:alpha
    a3=alpha[...,None]
    scatter=np.exp(-op.scatter_loss*a3**2) if op.scatter_loss else 1.
    linear=background+(scatter*op.radiance-background)*a3
    if j%128==0:assert np.array_equal(linear,op.composite(rgb,hdr.copy(),depth,[1],None)[1])
    g=linear@np.array([.2126,.7152,.0722],'f')
    assert g.dtype==np.float32 and g.min()>0
    if j:
        assert abs(float(alpha.mean())-base['opacity'][j-1])<1e-6
    gs.append(g);j+=1
 np.save(d/'tmp.npy',np.stack(gs));(d/'tmp.npy').replace(p)
 if i%15==0:print(i,j,flush=True)
assert j==19201
