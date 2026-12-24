from grain_common import *
d=Path('outputs/retreat01')
def table(p):return np.genfromtxt(p,names=True,delimiter=',')
P=table(d/'project240-286.csv');Q=table(root/'control/project240-286.csv')
print('velocity max diff',abs(P['velocityRMS']-Q['velocityRMS']).max())
assert len(P)==len(Q)==2520
A=table(d/'240/run286.csv')
print('pressure',P['post'].max(),'budget',A['rel'].max(),'final',A[-1])
s=table(d/'counts.csv')
q=table(root/'grain/counts.csv')
assert np.array_equal(s['live'],q['live'])
print('final transmission',s['transmission'][-1])
print('end rgb difference',np.abs(np.load(d/'rgb/199.npy')[-1].astype(float)-np.load(root/'grain/rgb/0.npy')[12]).mean())
for path in (root/'grain',d):
 rows=list(csv.DictReader(open(path/'10/stats.csv')))
 for r in rows:
    if r['period']=='recovery' and r['roi'] in ('all','near'):
        print(path,r['roi'],r['window'],r['events'],r['weighted_largest_pct'])
with open(out/'Retreat01-metrics.csv','w') as f:
 w=csv.writer(f)
 for j,path in enumerate([root/'grain',d]):
    rows=list(csv.reader(open(path/'10/stats.csv')))
    if not j:w.writerow(['version',*rows[0]])
    for row in rows[1:]:w.writerow([['Grain01','Retreat01'][j],*row])
