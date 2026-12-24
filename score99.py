"""Independent IEBCS scorecards, original 31 pixel preview offset."""
import sys
from pathlib import Path
from PIL import Image
import numpy as np,cv2 as cv
from src.events import event_image,EVENT_DTYPE
from benchmark_dust import score
cv.setNumThreads(1)
run=sys.argv[1]
def metrics(e,n):
 idx=np.searchsorted(e['t'],np.rint(np.linspace(0,1e7,n+1)),side='right')
 assert idx[0]==0 and idx[-1]==len(e)
 for i,(l,r) in enumerate(zip(idx,idx[1:])):
    if l==r:yield [i+1,0,0,np.nan,np.nan];continue
    x=e[l:r]
    m=np.zeros((194,346),'uint8')
    m[(x['y']*194./360).astype(int),(x['x']*346./640).astype(int)]=1
    sizes=cv.connectedComponentsWithStats(m,connectivity=8)[2][1:,4]
    a=m.sum()
    yield [i+1,r-l,a,(sizes==1).sum()/a,sizes.max()/a]
for name in ['old','P','S']:
 tag='F98high01' if name=='old' else 'F99'+run+name
 d=Path('outputs')/('volume'+tag)/'gust_front'
 dest=Path('outputs/full99')/run
 with np.load(d/'IEBCS.npz') as z:
    e=np.empty(len(z['t']),EVENT_DTYPE)
    for k in 'xytp':e[k]=z[k]
 assert np.isin(e['p'],[-1,1]).all() and np.all(e['t'][1:]>=e['t'][:-1])
 table=[]
 for n in (10000,2000,1000,300):
    a=np.array(list(metrics(e,n)))
    sel=(a[:,2]>=500)&(a[:,2]<1500)
    table.append([10000/n,len(e),(e['p']==1).sum(),(e['p']==-1).sum(),len(np.unique(e['t'])),n,(a[:,2]==0).sum(),*np.nanmedian(a[:,3:],0),sel.sum(),*(np.median(a[sel,3:],0) if sel.any() else [np.nan]*2)])
 np.savetxt(dest/(name+'-metrics.csv'),table,delimiter=',',header='ms,events,on,off,distinct_t,n,empty,iso,largest,n500,iso500,largest500',comments='')
 np.savetxt(dest/(name+'-frames.csv'),a,delimiter=',',header='frame,events,active,iso,largest',comments='')
 print(name,table[-1],flush=True)
 if name=='old':continue
 rows=[];idx=np.searchsorted(e['t'],np.rint(np.linspace(0,1e7,301)),side='right')
 (d/'preview_frames').mkdir(exist_ok=True)
 depth=np.load('outputs/volume92/gust_front/background.npz')['depth']
 sky=~np.isfinite(depth)|(depth<=0)|(depth>=4000)
 for i in range(301):
    q=e[idx[max(i-1,0)]:idx[i]]
    tau=np.load(d/'optical_depth'/f'{i:06}.npy')
    rows.append([i,(-np.expm1(-tau[sky])).mean(),len(q)])
    im=Image.new('RGB',(1280,391))
    with Image.open(d/'rgb'/f'{i:06}.png') as pic:im.paste(pic,(0,31))
    im.paste(Image.fromarray(event_image(q,(360,640))),(640,31))
    im.save(d/'preview_frames'/f'{i:06}.png',compress_level=1)
 np.savetxt(d/'replay.csv',rows,delimiter=',',header='frame,sky_mean_opacity,events',comments='')
 score(tag)
