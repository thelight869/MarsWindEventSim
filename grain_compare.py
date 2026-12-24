from grain_common import *
def collect(path):
 rows=list(csv.DictReader(open(path/'10/stats.csv')))
 for r in rows:
    a,b=periods[r['period']]
    w=np.load(path/'10'/(r['window']+'.npz'))
    ix=(w['ends']>a)&(w['ends']<=b)
    r['singletons']=int(w[r['roi']][ix,2].sum()) if r['roi']!='all346' else ''
 return rows
a1,a2=[collect(root/k) for k in ('control','grain')]
with open(out/'Grain01-metrics.csv','w') as f:
 w=csv.writer(f);w.writerow(['variant',*a1[0]])
 for name,rows in [('SGS02-20',a1),('Grain01',a2)]:
    for r in rows:w.writerow([name,*r.values()])
for u,v in zip(a1,a2):
 if (u['period'] in ['all','original','gust','dense','recovery','end'] and u['roi']=='near') or (u['period']=='all' and u['roi'] in ['all','ring']):
    print(u['period'],u['roi'],u['window'],*[tuple(round(float(q[k]),3) for k in ['events','singletons','isolated_pct','weighted_largest_pct','p95_largest_size']) for q in (u,v)])
