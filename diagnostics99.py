import csv,numpy as np,json
from pathlib import Path
d=Path('outputs/full99/pair01')
score=Path('docs/storm-reference/benchmarks')
def read(p):return np.genfromtxt(p,names=True,delimiter=',',encoding='utf-8-sig',dtype=None)
def regions():
 for k in ['old','P','S']:
    sub=d/('cuts-'+k)
    p=read(sub/'mass.csv')
    m=read(sub/'motion.csv')
    tag='F98high01' if k=='old' else 'F99pair01'+k
    area=score/tag
    z=read(area/'frames.csv')
    a=z['center'][120:181]
    assert len(p)==len(z)==301 and (p['frame']==np.arange(301)).all()
    s=read(area/'summary.csv')
    phases=read(area/'phases.csv')
    failed=[r['metric'] for r in read(area/'checks.csv') if r['result']!='pass']
    print(k,'visual',18-len(failed),'failed',failed)
    print('center min/median/max/low',a.min(),np.median(a),a.max(),(a<.05).sum())
    print('inventory at z>3, x±10 and z>3, y>20 and z>3 (4-6 median)',[np.median(p[c][120:181]) for c in ('above3m','mid3m','far3m')])
    print('coverage',phases['area40'],'motion',len(m),(m['dx']<0).sum())
    print('split clear entry texture n area_up/down sky_up/down',[float(s[f]) for f in 'split_seconds clear_frames entry tile_contrast valid_tiles_frames area_rise area_drop sky_rise sky_drop'.split()])
    print('event stats',read(d/(k+'-metrics.csv'))[-1])
def solver():
 a=read(d/'run0.csv')
 p,s=[a[a['tag']==k] for k in ['P','S']]
 assert np.array_equal(p['frame'],np.arange(301)) and np.array_equal(p['frame'],s['frame'])
 for k in ('post','pre','bed','n','cycles'):assert np.array_equal(p[k],s[k])
 assert (p['post']<=.001).all() and (p['post']/p['pre']<=.001).all()
 print('steps time elapsed peak',p['n'].sum(),p['step_s'].sum(),s['elapsed_s'][-1],p['peak_MiB'].max())
 for name in ('pre','post','cycles'):
    x=p[name];print(name,x.min(),np.median(x),x.max())
 print('worst ratio',(p['post']/p['pre']).max())
 for r in (p,s):
    print(r['tag'][0],r['min'].min(),r['rel'].max(),r[-1])
    assert r['min'].min()>=0 and r['rel'].max()<.01
def gap():
 for k in ['old','P','S']:
    sub=d/('cuts-'+k)
    with (sub/'mass.csv').open() as f:z=list(csv.reader(f))[121:182]
    if z:print(k,len(z),np.median(np.array(z,dtype=float)[:,1:],0))
if __name__=='__main__':solver();regions()
