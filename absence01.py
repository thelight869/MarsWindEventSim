from mstorm_common import *
import analyze96 as old
import v10common
m=np.load('outputs/mvp01/surface.npz')['material']
y,x=np.mgrid[:360,:640]
regions={'all':x>=0,'top':y<120,'middle':(y>=120)&(y<240),'lower':y>=240,'central':(x>=256)&(x<384)&(y>=25)&(y<105),'rock':m==2,'gravel':m==3,'soil':(m==1)&(y>=240)}
root=Path('outputs/absence01')
def setup(obj):
 obj.op.opacity=lambda *args:np.zeros_like(obj.depth)
 _,u=obj.op.composite(obj.rgb,obj.hdr.copy(),obj.depth,[1],None)
 weights=np.array([.2126,.7152,.0722],'f')
 return u@weights,obj.op.radiance@weights,obj.op.scatter_loss
def calc(tau,cfg):
 g,d,k=cfg;alpha=-np.expm1(-tau)
 return np.log1p(10000*(g+(np.exp(-k*alpha**2)*d-g)*alpha))
oc=setup(old);nc=setup(a)
for tag,src,cfg in [('MVP',sys.modules['mstorm_common'],nc),('V10',v10common,oc)]:
 vals=[];al=[];alt=[]
 for i in range(301):
    block=np.load(src.folder(240)/f'{i:03}.npy',mmap_mode='r')
    for tau in block[15::16] if i else block:
        vals.append(calc(tau,cfg));al.append(-np.expm1(-tau))
        if tag=='MVP':alt.append(calc(tau,oc))
    if i%75==0:print(tag,i,flush=True)
 vals=np.stack(vals);al=np.stack(al)
 if alt:alt=np.stack(alt)
 e,t=src.stream(240)
 with open(root/f'{tag}.csv','w') as f:
    w=csv.writer(f);w.writerow('interval,region,pixels,events,active_pct,logTV,alphaTV,below024_pct,oldStyleTV,quiet_high_range_pct'.split(','))
    for name,l,h in [('all',0,1200),('gust',324,396),('gap',480,720),('dense',816,876),('7s',836,840)]+[(str(j),120*j,120*j+120) for j in range(10)]:
        lo,hi=t.searchsorted(np.rint(np.array([l,h])*1e6/120),side='right')
        z=e[lo:hi]
        counts=np.bincount(z['x'].astype(int)+640*z['y'].astype(int),minlength=640*360).reshape(360,640)
        def tv(v):return np.abs(np.diff(v[l:h+1],axis=0)).sum(0)
        A=tv(vals);B=tv(al);C=tv(alt) if tag=='MVP' else A
        span=np.ptp(vals[l:h+1],axis=0)
        if name in ['all','gust','dense']:np.savez(root/(tag+name+'.npz'),log=A,events=counts)
        for r,b in regions.items():
            w.writerow([name,r,b.sum(),counts[b].sum(),(counts[b]>0).mean()*100,A[b].mean(),B[b].mean(),(span[b]<.24).mean()*100,C[b].mean(),((span[b]>.29)&(counts[b]==0)).mean()*100])
 del vals,al,alt
