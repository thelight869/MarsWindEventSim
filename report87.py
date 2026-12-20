"""Paired 10 s fixed-view diagnostic. All windows use the same simulation clock."""
from export8 import Path,ff,Image,ImageDraw,cv,np,sys
from compare84 import stats
from audit86 import check
from direction85 import direction
from flow85 import evaluate
import csv
out=Path('outputs/texture87')
out.mkdir(exist_ok=True)
phase=np.genfromtxt('docs/storm-reference/phase-frames.csv',delimiter=',',names=True)['phase'][np.rint(np.linspace(0,162,301)).astype(int)]
def folder(k):return Path('outputs')/('volume'+str(k))/'gust_front'
def frame(k,i):
    return Image.open(folder(k)/'preview_frames'/f'{i:06d}.png').convert('RGB')
def volume(k,i):
    with np.load(folder(k)/'volume'/f'{i:06d}.npz') as f:
        return f['extinction'],f['velocity'].astype('f')
def analyze(k):
    d=folder(k)
    dyn=np.genfromtxt(d/'dynamics_samples.csv',delimiter=',',names=True)
    assert len(dyn)==301
    err=abs(dyn['volume_in']-dyn['volume_out']-dyn['volume_mass'])/np.maximum(dyn['volume_in'],1e-8)
    e=np.load(d/'events.npz')
    mask=np.zeros((301,194,346),bool)
    mask[np.rint(e['t']*.00003).astype(int),(e['y']*194./360).astype(int),(e['x']*346./640).astype(int)]=True
    print(k,'input',dyn['volume_in'][-1],'closure',err.max(),'events',len(e['x']))
    with np.load(d/'volume/000000.npz') as meta:
        cell,bottom=float(meta['cell']),float(meta['lower'][2])
    rows=[];audit=[];texture=[];features=[];flow=[]
    for i in range(301):
        y=np.array(frame(k,i))[31:,:640].astype('f')@np.array([.2126,.7152,.0722],'f')
        if i==0: clear=y
        tau=np.load(d/'optical_depth'/f'{i:06d}.npy').astype('f')
        audit.append([np.mean(x[25:106].reshape(81,10,64),axis=(0,2)) for x in (tau,abs(y-clear))])
        q=y[25:106,40:600]
        band=cv.GaussianBlur(q,(0,0),1.5)-cv.GaussianBlur(q,(0,0),9)
        texture.append([band.std(),*stats(mask[i])])
        z=cv.resize(y[150:330,20:620],(400,180),interpolation=cv.INTER_AREA)
        rows.append((z-cv.GaussianBlur(z,(13,13),2)).reshape(9,20,20,20).std((1,3)))
        features.append([y[32:117,60:570].mean(),np.ptp(np.percentile(y[174:245,320:420],[5,95]))])
        if i%3==0:
            c,v=volume(k,i)
            assert c.min()>=0
            if i>0:
                flow.append([i-3,phase[i-3],*direction(last,vel,cell,bottom),*evaluate(last,vel,c,cell)])
            last,vel=c,v
    np.savetxt(out/f'flow{k}.csv',flow,delimiter=',',header='frame,phase,valid,along,cross,ratio,n,uniform_error,local_error',comments='')
    audit=np.array(audit)
    with open(out/f'entry{k}.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['channel','level','passed',*range(10)])
        for j,levels in enumerate(([.02,.04,.08],[2,4,8])):
            for threshold in levels:
                t,ok=check(audit,j,threshold)
                w.writerow([j,threshold,ok,*t]);print(j,threshold,ok,t)
    ref=np.median(rows[:20],0)
    ok=ref>=2
    g=[]
    for row in rows:
        m=(row<=.6*ref)&ok
        n,_,s,_=cv.connectedComponentsWithStats(m.astype('uint8'),connectivity=4)
        if n<2:g.append([0,np.nan,0]);continue
        r=s[1:][s[1:,4].argmax()]
        g.append([m.sum()/ok.sum(),r[4]/m.sum(),r[2]/20])
    a=np.c_[np.arange(301),phase,g,features/np.median(features[:20],0),texture]
    header='frame,phase,area,connected,width,sky,rock,texture,active,right,isolated,largest'
    np.savetxt(out/f'frame{k}.csv',a,delimiter=',',header=header,comments='')
    with open(out/f'phases{k}.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['stat',*header.split(',')])
        for j in range(1,8):
            b=a[phase==j]
            for label,x in [('first',b[0]),('median',np.nanmedian(b,0)),('p90',np.nanpercentile(b,90,axis=0)),('last',b[-1])]:
                w.writerow([label,*x])
            if j>=5:
                print(j,np.round(np.nanmedian(b,0),4))
                print('flow',np.round(np.nanmedian(np.array(flow)[np.array(flow)[:,1]==j],0),4))
if __name__=='__main__':
    analyze(int(sys.argv[1]))
