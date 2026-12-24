from mstorm_common import *
import mvp_adapter
d=Path('outputs/sparse01')
A=np.load('outputs/mvp01/surface.npz')['material']
Y,X=np.indices(A.shape)
regions=dict(full=X>=0,bottom=Y>=240,sand=(Y>=240)&(A==1),gravel=(Y>=240)&(A==3),rock=A==2,sky=A==0,central=(Y>=25)&(Y<105)&(X>=256)&(X<384),horizon=(Y>=105)&(Y<165))
phases={'all':(0,300),'gust':(81,99),'gap':(120,180),'dense':(204,219),'7s':(209,210),'3s':(89,90)}
e,t=stream(240)
def counts(l,h):
 i,j=t.searchsorted(np.rint(np.array([l,h])*1e6/30),'right')
 z=e[i:j];return np.bincount(z['x'].astype(int)+640*z['y'].astype(int),minlength=230400).reshape(A.shape)
rgb,hdr,depth,op=mvp_adapter.load()
op.opacity=lambda *args:np.zeros_like(depth,dtype='f')
_,b=op.composite(rgb,hdr.copy(),depth,[1],None)
L=np.array([.2126,.7152,.0722],'f');B=b@L;S=op.radiance@L
P=folder(240)
def logs(j):
 z=np.load(P/f'{j:03}.npy')
 alpha=-np.expm1(-z)
 l=B+(np.exp(-op.scatter_loss*alpha**2)*S-B)*alpha
 op.opacity=lambda *args:alpha[-1]
 _,h=op.composite(rgb,hdr.copy(),depth,[1],None)
 assert abs(h@L-l[-1]).max()<1e-6
 return np.log1p(l*10000)
lo=logs(0)[0];hi=lo.copy();left=lo
chunks={}
for i in range(1,301):
 l=logs(i);mn=l.min(0);mx=l.max(0)
 for key,(s,h) in phases.items():
    if s<i<=h:
        if i==s+1:chunks[key]=(left.copy(),left.copy())
        a,b=chunks[key];np.minimum(a,mn,out=a);np.maximum(b,mx,out=b)
 left=l[-1].copy()
 if i%30==0:print(i,flush=True)
with open(d/'regions.csv','w') as f:
 w=csv.writer(f);w.writerow('phase,region,pixels,events,zeroPct,medianLogRange,quietBelow24Pct,quietBelow10Pct,quietAbove50,medianEvents'.split(','))
 for key,(s,h) in phases.items():
    a,b=chunks[key];v=b-a;n=counts(s,h)
    np.savez_compressed(d/(key+'.npz'),logrange=v,counts=n)
    for k,m in regions.items():
        q=v[m&(n==0)]
        row=[key,k,m.sum(),n[m].sum(),(n[m]==0).mean()*100,np.median(v[m]),(q<.24).mean()*100 if q.size else None,(q<.10).mean()*100 if q.size else None,(q>.50).sum(),np.median(n[m])]
        w.writerow(row)
        if k in ['rock','gravel','central','full']:print(*row)
