from pathlib import Path
import numpy as np,csv
d=Path('outputs/tail01')
a=np.genfromtxt(d/'grain.csv',names=True,delimiter=',').reshape(-1,3)
b=np.genfromtxt('outputs/retreat01/counts.csv',names=True,delimiter=',')
assert len(b)==len(a)==601
assert np.array_equal(a['live'].sum(1),b['live'])
for key in ['born','rest','out','bounce']:
 assert np.array_equal(a[key if key!='bounce' else 'bounces'][:,0],b['exit' if key=='out' else key])
print('last birth interval ends',(np.nonzero(np.diff(b['born']))[0][-1]+1)/30)
for k in range(3):
 n=a['live'][:,k]
 print(k,'last',np.flatnonzero(n)[-1]/30,'12s-14s',n[360],n[420],n[420]/n[360])
for i in range(300,461,15):print(i/30,a['live'][i],a['mean_vx'][i],a['mean_vz'][i])
with open('../../outputs/Tail01-grains.csv','w') as f:
 w=csv.writer(f);w.writerow(['time_s','diameter_mm','airborne','mean_vx_m_s','mean_vz_m_s','mean_speed_m_s','mean_height_m'])
 for r in a.flatten():w.writerow([r['tick']/1920,['0.45-0.80','0.80-1.15','1.15-1.50'][int(r['bin'])],int(r['live']),*[r[k] if r['live'] else '' for k in ('mean_vx','mean_vz','mean_speed','mean_height')]])
