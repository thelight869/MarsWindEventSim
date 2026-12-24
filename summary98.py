from base98 import *
import json,sys
def collect():
 data={}
 for name in ('ref02','fine01','high01'):
    d=root/name
    a=np.genfromtxt(d/'run.csv',delimiter=',',names=True)
    assert np.array_equal(a['frame'],np.arange(301))
    assert min(a['min'])>=0 and np.isfinite(a['max']).all() and max(a['rel'])<.01
    data[name]=dict(step_s=a['step_s'].sum(),elapsed=a['elapsed_s'][-1],peak_MiB=a['peak_MiB'].max(),substeps=int(a['n'].sum()),min=a['min'].min(),max=a['max'].max(),closed=float(open('logs/full-'+name).readlines()[1].split()[1]),max_residual=a['rel'].max(),median_div=np.median(a['div_after']),median_initial_div=np.median(a['div_before']),end_inventory=a['inventory'][-1],bed_source=a['bed'][-1],input=a['added'][-1],loss=a['lost'][-1])
    if name=='ref02':continue
    t='F98'+name
    card=Path('docs/storm-reference/benchmarks')/t
    rows=lambda p:list(csv.DictReader(p.open(encoding='utf-8-sig')))
    b=rows(card/'summary.csv')[0]
    data[name]['visual']={k:float(v) for k,v in b.items() if k not in ('take','mode')}
    data[name]['phase']=[float(x['area40']) for x in rows(card/'phases.csv')]
    data[name]['failed']=[x['metric'] for x in rows(card/'checks.csv') if x['result']!='pass']
    events=rows(Path('outputs')/('volume'+t)/'gust_front/metrics.csv')
    data[name]['events']=[r for r in events if r['windows']=='300']
 m=np.genfromtxt(root/'high01/motion.csv',delimiter=',',names=True)
 data['motion']={'valid':len(m),'downwind':int((m['dx_px']<0).sum()),'aligned45':int((-m['dx_px']>=abs(m['dy_world_px'])).sum()),'median_dx':np.median(m['dx_px'])}
 a=np.genfromtxt(root/'common.csv',delimiter=',',names=True)
 assert len(a)==301
 data['grid']={k:np.median(a[k][61:]) for k in a.dtype.names[1:]}
 data['grid']['max_budget_error']=max(a['coarsening_rel'])
 return data
if __name__=='__main__':
 d=collect();(root/'summary.json').write_text(json.dumps(d,indent=2));print(json.dumps(d,indent=2))
