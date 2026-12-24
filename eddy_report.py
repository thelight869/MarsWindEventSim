from th01common import *
root=Path("outputs/light02")
d=Path('outputs/sgs02')
check=np.loadtxt(d/'check.csv')
assert len(check)==301
proj=np.genfromtxt(d/'project240-0.csv',delimiter=',',names=True)
assert len(proj)==2400
def read(path):
 return list(csv.DictReader(open(path/'10/stats.csv')))
old,new=read(root),read(d)
assert len(old)==len(new)
with open(out/'SGS02-metrics.csv','w') as f:
 w=csv.writer(f);w.writerow(['version',*old[0].keys()])
 for v,rows in zip(['light02','sgs01','sgs02'],[old,read(Path('outputs/sgs01')),new]):
    for r in rows:w.writerow([v,*r.values()])
for a1,b1 in zip(old,new):
 if (a1['period'],a1['roi']) in [('dense','central'),('dense','near'),('all','all'),('gust','near'),('gust','ring'),('all','near'),('all','ring')]:
    print(a1['period'],a1['roi'],a1['window'],*[tuple(round(float(q[k]),3) for k in ['events','coverage_pct','weighted_largest_pct','p95_largest_size']) for q in [a1,b1]])
print('peak block mean tau',check[:,1].max(),'pressure',proj['post'].max())
for path in (root,d):
 a1=np.concatenate([np.load(path/f'g{i:03}.npy',mmap_mode='r')[:,25:105,256:384].copy() for i in range(205,220)])
 assert len(a1)==960
 z=np.log1p(a1.astype(float)*10000)
 r=np.ptp(z,axis=0)
 print(path,'central mean luminance',a1.mean(),'median log span',np.median(r),'below 0.1',np.mean(r<.1))
