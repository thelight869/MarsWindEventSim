"""Immutable scorecards for 10 s fixed-view dust takes. Run at the project root."""
import csv,hashlib,json,re,sys
from pathlib import Path
from export8 import cv,Image,np
from audit86 import check
from local92 import longest
root=Path('docs/storm-reference/benchmarks')
def csvfile(path,rows):
    with path.open('x',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def read(path):return np.genfromtxt(path,names=True,delimiter=',')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def median(x):
    a=np.array(x);return float(np.nanmedian(a)) if np.isfinite(a).any() else np.nan
def tiles(x):return x.reshape(4,20,32,20).transpose(0,2,1,3).reshape(-1,400)
def score(k):
    if not re.fullmatch('[a-zA-Z0-9_-]+',k):raise ValueError('Invalid take ID')
    dst=root/k
    if dst.exists():raise FileExistsError('Use a new ID to preserve the recorded take')
    base=Path('outputs')/('volume'+k); d=base/'gust_front'
    replay=(d/'replay.csv').exists()
    data=read(d/('replay.csv' if replay else 'dynamics_samples.csv'))
    assert len(data)==301
    if replay:assert np.array_equal(data['frame'],np.arange(301))
    else:assert np.allclose(data['t_us']/1e6,np.arange(301)/30,atol=1e-6)
    ref=read(root.parent/'phase-frames.csv')[np.rint(np.linspace(0,162,301)).astype(int)]
    rows=[];details=[];entry=[]
    for i in range(301):
        tau=np.load(d/'optical_depth'/f'{i:06d}.npy').astype('f')
        y=np.asarray(Image.open(d/'preview_frames'/f'{i:06d}.png'))[31:,:640,:3].astype('f')@np.array([.2126,.7152,.0722],'f')
        assert y.shape==tau.shape==(360,640) and np.isfinite(tau).all() and tau.min()>=0
        if not i:clear=y
        entry.append([x[25:106].reshape(81,10,64).mean((0,2)) for x in (tau,abs(y-clear))])
        a=1-np.exp(-tau[25:105]); m=tiles(a).mean(1);sel=(m>=.25)&(m<.75)
        z=y[25:105]
        h=cv.GaussianBlur(z,(0,0),1.)-cv.GaussianBlur(z,(0,0),4.)
        tc=median(tiles(h)[sel].std(1)) if sel.sum()>=8 else np.nan
        z=y[25:106,40:600]
        tex=(cv.GaussianBlur(z,(0,0),1.5)-cv.GaussianBlur(z,(0,0),9)).std()
        z=cv.resize(y[150:330,20:620],(400,180),interpolation=cv.INTER_AREA)
        details.append((z-cv.GaussianBlur(z,(13,13),2)).reshape(9,20,20,20).std((1,3)))
        rows.append(dict(frame=i,seconds=i/30,phase=int(ref['phase'][i]),sky=data['sky_mean_opacity'][i],
                         **dict(zip('left lmid center rmid right'.split(),a.reshape(80,5,128).mean((0,2)))),
                         tiles=int(sel.sum()),tile_contrast=tc,texture=tex))
    start=np.median(details[:20],0);ok=start>=2
    assert ok.any()
    for i,(r,z) in enumerate(zip(rows,details)):
        for loss in (30,40,50):
            mask=(z<=(1-loss/100)*start)&ok
            r['area'+str(loss)]=mask.sum()/ok.sum()
            if loss==40:
                n,_,s,_=cv.connectedComponentsWithStats(mask.astype('uint8'),connectivity=4)
                b=s[1:][s[1:,4].argmax()] if n>1 else None
                r.update(connected=b[4]/mask.sum() if n>1 else np.nan,width=b[2]/20 if n>1 else 0)
        r['reference_area']=ref['area'][i]
    col=lambda key:np.array([r[key] for r in rows])
    edges=[]
    for j,levels in enumerate(([.02,.04,.08],[2,4,8])):
        for t in levels:
            times,passed=check(np.array(entry),j,t)
            edges.append(dict(channel=['tau','brightness'][j],level=t,passed=passed,**{'bin'+str(i):v for i,v in enumerate(times)}))
    split=(col('center')<.05)&(col('left')>.10)&(col('right')>.10)
    lo,hi=longest(split)
    s=dict(split_seconds=(hi-lo)/30,clear_frames=int(((col('sky')<.05)&(col('area40')<.05))[120:211].sum()),
           entry=sum(r['passed'] for r in edges),tile_contrast=median(col('tile_contrast')))
    for key in ['area','sky']:
        a=col('area40' if key=='area' else 'sky');delta=a[15:]-a[:-15]
        s[key+'_rise']=max(0,delta.max());s[key+'_drop']=max(0,-delta.min())
    phases=[]
    for j in range(1,8):
        idx=np.where(col('phase')==j)[0]
        p=dict(phase=j,start=idx[0],end=idx[-1],area_first=col('area40')[idx[0]],area_last=col('area40')[idx[-1]])
        for key in ['area30','area40','area50','connected','width','sky','texture','tile_contrast','reference_area']:
            a=col(key)[idx]
            p[key]=median(a);p[key+'_valid']=np.isfinite(a).sum()
            p[key+'_p90']=np.nanpercentile(a,90) if np.isfinite(a).any() else np.nan
        phases.append(p)
        if j>=4:s[f'texture{j}']=p['texture']
        if j>=6:
            for key in ['area','connected','width']:
                s[key+str(j)]=p['area40' if key=='area' else key]
    limits=list(csv.DictReader((root/'limits.csv').open(encoding='utf-8-sig')))
    tests=[]
    for row in limits:
        name=row['metric'];v=s[name];t=float(row['limit'])
        valid=np.isfinite(v) and (not name.startswith('connected') or phases[int(name[-1])-1]['connected_valid']==(col('phase')==int(name[-1])).sum())
        flag='missing' if not valid else ('pass' if (v>=t if row['bound']=='min' else v<=t) else 'fail')
        tests.append(dict(**row,value=v,result=flag))
    summary=dict(take=k,mode='HDR replay' if replay else 'native',valid_tiles_frames=np.isfinite(col('tile_contrast')).sum(),
                 usable_ground_cells=ok.sum(),center_min_4_6=col('center')[120:181].min(),**s)
    dst.mkdir()
    for name,table in [('frames',rows),('phases',phases),('entry',edges),('checks',tests),('summary',[summary])]:
        csvfile(dst/(name+'.csv'),table)
    video=base/'rgb-events.mp4'
    (dst/'provenance.json').write_text(json.dumps({'input':str(d),'mode':summary['mode'],'sha256':{str(p):digest(p) for p in [video,Path(__file__),root/'limits.csv',root.parent/'phase-frames.csv'] if p.exists()}},indent=2))
    print(k,summary,[r['metric'] for r in tests if r['result']!='pass'],flush=True)
if __name__=='__main__':
    for k in sys.argv[1:]:score(k)
    summaries=[]
    for p in sorted(root.glob('*/summary.csv')):
        with p.open(encoding='utf-8-sig') as f:summaries.extend(csv.DictReader(f))
    if summaries:
        tmp=root/'history.tmp'
        csvfile(tmp,summaries);tmp.replace(root/'history.csv')
