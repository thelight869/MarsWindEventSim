from pathlib import Path
import csv,sys
import numpy as np
from export8 import analyse
out=Path('outputs/density9')
def read(path):
    return np.genfromtxt(path,delimiter=',',names=True)
ref=read('docs/storm-reference/phase-frames.csv')[np.rint(np.linspace(0,162,211)).astype(int)]
def verify(seed):
    data=[]
    for version in ['volume83','volume91']:
        name=version if seed==42 else 'verify'+version+'/seed'+str(seed)
        base=Path('outputs')/name
        d=base/'gust_front' if seed==42 else base
        if not (base/'progress.csv').exists(): analyse(name,d)
        a=read(base/'progress.csv')
        e=read(d/'wind_labels.csv')['events']
        assert len(a)==len(e)==211 and a['balance_error'].max()<.01
        print(seed,version,'events',sum(e),'input',read(d/'dynamics_samples.csv')['volume_in'][-1],'closure',max(a['balance_error']))
        data.append((a,e))
    with open(out/f'summary-{seed}.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow('phase metric target old50 new50 old90 new90 first_error last_error worst_frame missing_old missing_new old_value new_value passed'.split())
        for j in range(1,8):
            m=ref['phase']==j
            for k in ['area','ridge','rock','sky','connected','width','events']:
                target=(k=='area' and j in (2,5,6)) or (k=='ridge' and j in (3,4)) or (k=='rock' and j in (6,7))
                a,b=[e[m] if k=='events' else 100*z[k][m] for z,e in data]
                missing=[np.isnan(z).mean() for z in (a,b)]
                av,bv=[np.nanmedian(z) if np.isfinite(z).any() else np.nan for z in (a,b)]
                vals=['']*7
                passed=''
                if k in ['area','ridge','rock','sky']:
                    u,v=[abs(z-100*ref[k][m]) for z in (a,b)]
                    x,y=np.percentile(u,[50,90])
                    t,q=np.percentile(v,[50,90])
                    vals=[x,t,y,q,v[0],v[-1],np.flatnonzero(m)[v.argmax()]]
                    passed=(t<=x*.75 and q<=y+5) if target else t<=x+5
                    if target:print(j,k,round(x,2),round(t,2),passed)
                elif k in ['connected','width'] and j>=6:
                    passed=max(missing)==0 and bv>=av-5
                w.writerow([j,k,target,*vals,*missing,av,bv,passed])
if __name__=='__main__':
    for s in sys.argv[1:]:verify(int(s))
