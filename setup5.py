import numpy as np,json
from pathlib import Path
from src.dynamics import SpatialWind
p=Path('outputs/motion4')
c=json.loads((p/'new.json').read_text(encoding='utf-8-sig'))
ex=json.loads((p.parent/'gust-front-mvp-v3/experiments.json').read_text())
ex['experiments'][0]['schedule'][0].update(direction=180,speed=6.8)
(p/'west.json').write_text(json.dumps(ex,indent=2))
f=c['dynamics']['field']
f.update(eddy_current_xy_m_s=[-6.8,0],origin_xy_m=[10,0])
f['gust_fronts'][0]['center_xy_m']=[13,0]
def save(k):
 w=SpatialWind(f,np.random.SeedSequence([42,1]))
 for y in [0,-2.8]:print(y,[round(float(np.mean([np.linalg.norm(w.sample([[0,y,1.5]],t,6.8,180)) for t in i+np.arange(120)/120])),3) for i in range(4)])
 (p/(k+'.json')).write_text(json.dumps(c,indent=2))
save('west4')
c['dynamics']['domain_m']=[-14,19,-4,4]
c['dust'].update(origin=[5,-1,1.15],spread=[6,2.8,1],capacity=3000)
o=c['camera']['aerosol']
o.update(parcel_sigma_m=[.072,.026,.12],parcel_optical_depth=.045)
o['filaments'].update(length_m=.044,width_m=.005,peak_optical_depth=.11)
save('near5')
