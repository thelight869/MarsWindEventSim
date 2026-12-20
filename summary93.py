from pathlib import Path
import numpy as np,csv,sys
root=Path('outputs/event93')
dest=Path('docs/storm-reference/event93');dest.mkdir(exist_ok=True)
def read(k):
    a=np.genfromtxt(root/(k+'.csv'),delimiter=',',names=True)
    assert len(a)==13300 and len(set(a['count'][a['hz']==h].sum() for h in (1000,200,100,30)))==1
    assert (a['unique']<=a['count']).all() and (a['on']<=a['count']).all()
    return a
data={p.stem:read(p.stem) for p in sorted(root.glob('1???.csv'))}
assert len(data)==9
data['real']=np.concatenate(list(data.values()))
if 'sim' in sys.argv:
    for f in (30,120,240):data['sim'+str(f)]=read('sim'+str(f))
with open(dest/'metrics.csv','w',newline='') as file:
    w=csv.writer(file)
    w.writerow('source wind hz activity windows events empty_fraction duplicate_fraction on_fraction active_p50 active_p90 isolated_p50 largest_p50 right_p50'.split())
    for k,a in data.items():
        for h in [1000,200,100,30]:
            u=a[a['hz']==h]
            for lo,hi in [(-1,99),(0,2),(2,4),(4,6),(6,8),(8,99)]:
                b=u[(u['wind']>=lo)&(u['wind']<hi)]
                for left,right in [(-1,100000),(1,100),(100,500),(500,1500),(1500,3000),(3000,100000)]:
                    q=b[(b['active']>=left)&(b['active']<right)]
                    if not len(q):continue
                    n=int(q['count'].sum())
                    m=q[q['active']>0]
                    w.writerow([k,'all' if lo<0 else f'{lo}_to_{hi}',h,'all' if left<0 else f'{left}_to_{right}',len(q),n,(q['count']==0).mean(),1-q['unique'].sum()/n if n else '',q['on'].sum()/n if n else '',*np.percentile(q['active'],[50,90]),*[np.median(m[s]) if len(m) else '' for s in ('isolated','largest','right')]])
