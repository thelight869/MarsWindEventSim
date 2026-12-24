from grain_common import *
d=Path('outputs/far01')
def table(p):return np.genfromtxt(p,names=True,delimiter=',')
P=table(d/'project240-0.csv')
w0=table('outputs/sgs02/project240-0.csv');w1=table('outputs/retreat01/project240-286.csv')
Q=np.r_[w0,w1[w1['tick']>=19200]]
assert len(P)==len(Q)==4800
for k in ('pre','post','velocityRMS'):
 delta=abs(P[k]-Q[k]).max();print(k,delta)
 assert delta<1e-5
A=table(d/'240/run0.csv')
print('pressure',P['post'].max(),'budget',A['rel'].max(),'final',A[-1])
s=table(d/'counts.csv')
assert len(s)==601 and s[-1]['live']==0
print('final',s[-1],'minimum',s['transmission'].min(),'time',s['transmission'].argmin()/30)
print('end rgb difference',np.abs(np.load(d/'rgb/199.npy')[-1].astype(float)-np.load(d/'rgb/0.npy')[12]).mean())
for path in [Path('outputs/retreat01'),d]:
 rows=list(csv.DictReader(open(path/'10/stats.csv')))
 for r in rows:
    if r['period'] in ('all','dense') and r['roi'] in ('all','near','central') and r['window']=='full':
        print(path,r['period'],r['roi'],r['events'],r['weighted_largest_pct'])
with open(out/'Far01-metrics.csv','w') as f:
 w=csv.writer(f)
 for j,path in enumerate([Path('outputs/retreat01'),d]):
    rows=list(csv.reader(open(path/'10/stats.csv')))
    if not j:w.writerow(['version',*rows[0]])
    for row in rows[1:]:w.writerow([['Retreat01','Far01'][j],*row])
