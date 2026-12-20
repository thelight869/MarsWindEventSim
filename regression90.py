"""Regression report for fixed 301-frame takes scored with report87.py."""
from regional90 import margins,out
import csv,sys,json
from pathlib import Path
import numpy as np

def read(path):return np.genfromtxt(path,names=True,delimiter=',')
def measure(k):
    src=Path('outputs/texture87')
    a=read(src/f'frame{k}.csv')
    d=read(f'outputs/volume{k}/gust_front/dynamics_samples.csv')
    c=json.loads(Path(f'configs/volume{k}.json').read_text())
    g=read(src/f'flow{k}.csv')
    assert len(a)==len(d)==301 and np.allclose(a['frame']/30,d['t_us']/1e6,atol=1e-6)
    with open(src/f'entry{k}.csv') as f:
        checks=[row['passed']=='True' for row in csv.DictReader(f)]
    area=a['area'];sky=d['sky_mean_opacity']
    res={'left_margin':margins(c)[0],'right_margin':margins(c)[1],
         'entry':int(len(checks)==6 and all(checks)),
         'clear_frames':int(((sky<.05)&(area<.05))[120:211].sum()),
         'entrained':d['entrained'].sum(),
         'closure':np.max(abs(d['volume_in']-d['volume_out']-d['volume_mass'])/np.maximum(d['volume_in'],1e-8))}
    for key,y in [('area',area),('sky',sky)]:
        diff=y[15:]-y[:-15]
        res[key+'_rise']=diff.max()
        res[key+'_drop']=max(0,-diff.min())
    for j in (4,5,6,7):
        res['texture'+str(j)]=np.median(a['texture'][a['phase']==j])
    for j in (6,7):
        m=a['phase']==j
        for key in ('area','connected','width','largest','isolated'):
            res[key+str(j)]=np.median(a[key][m])
    h=g[g['phase']==6]
    res['anisotropy']=np.nanmedian(h['ratio'])
    res['flow_ratio']=np.nanmedian(h['local_error'])/max(np.nanmedian(h['uniform_error']),1e-10)
    from local92 import longest,local
    cache=out/f'local{k}.csv'
    if not cache.exists():local(str(k))
    regions=read(cache)
    assert np.array_equal(regions['frame'],a['frame'])
    split=(regions['center']<.05)&(regions['left']>.1)&(regions['right']>.1)
    start,end=longest(split)
    res['split_seconds']=(end-start)/30
    res['tile_contrast']=np.nanmedian(regions['texture'])
    return res
def compare(versions):
    out.mkdir(exist_ok=True,parents=True)
    ref=measure(87)
    # Engineering screens only. A pass never substitutes for blind viewing.
    limits={'left_margin':('min',1),'right_margin':('min',1),'entry':('min',1),
            'clear_frames':('max',0),'entrained':('min',1),'closure':('max',.01),
            'anisotropy':('min',2),'flow_ratio':('max',1)}
    limits['split_seconds']=('max',.2)
    # Use the earlier detailed take as a visual reference, not a physical calibration.
    from local92 import local
    if not (out/'local84.csv').exists():local('84')
    limits['tile_contrast']=('min',.8*np.nanmedian(read(out/'local84.csv')['texture']))
    for key in ref:
        if key.startswith(('area_','sky_')):limits[key]=('max',max(.2,ref[key]+.05))
        if key.startswith('texture'):limits[key]=('min',.8*ref[key])
        if key.startswith(('area6','area7','connected','width','isolated')):limits[key]=('min',ref[key]-.05)
        if key.startswith('largest'):limits[key]=('max',ref[key]+.05)
    failures=[]
    with open(out/'regression.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['take','metric','value','bound','limit','passed'])
        for k in versions:
            m=measure(k)
            assert m.keys()==limits.keys()
            bad=[]
            for key,x in m.items():
                op,threshold=limits[key]
                ok=bool(np.isfinite(x) and (x>=threshold if op=='min' else x<=threshold))
                w.writerow([k,key,x,op,threshold,ok])
                if not ok:bad.append(key)
            print(k,'review required',bad)
            failures.extend(bad)
    return failures
if __name__=='__main__':
    bad=compare(sys.argv[1:] or [87,88,89])
    if sys.argv[1:] and bad:sys.exit(1)
