import numpy as np,torch
from pathlib import Path
dirs=[Path('outputs')/p for p in ['light02','sgs02','sgs01']]
def load(p):return np.genfromtxt(p,delimiter=',',names=True)
aa,bb,cc=[load(d/'project240-0.csv') for d in dirs]
assert len(aa)==len(bb)==2400
print('pressure difference',np.max(abs(aa['post']-bb['post'])))
for d in dirs:
 a=load(d/'240/run0.csv')
 assert len(a)==300
 print(d,'relative budget max',a['rel'].max(),'final mass',a['mass'][-1], 'added',a['added'][-1],'lost',a['lost'][-1])
 state=torch.load(d/'pair240.pt',map_location='cpu')
 assert state['i']==285
 c=state[240]['c'].numpy().reshape(640,320,96)
 solid=np.load('outputs/mvpstorm/ground.npz')['solid']
 h=-2+(np.arange(96)+.5)*.125-solid[:,:,None]
 assert c[h<=0].max()==0
 np.save(Path('outputs/sgs02')/(d.name+'-section.npy'),c[:,120,:])
 for name,mask in [('low',(h>0)&(h<1)),('high',(h>=1)&(h<4))]:
    x=c[1:-1];m=mask[1:-1]&mask[:-2]&mask[2:]
    print(name,'norm x second diff',np.abs(c[2:]-2*x+c[:-2])[m].sum()/x[m].sum())
 del state,c
