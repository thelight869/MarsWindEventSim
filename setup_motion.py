from probe_dust import *
import cv2,json
from src.dynamics import SpatialWind
out=Path('outputs/motion4')
rows=[]
for p in sorted(out.glob('*.npz')):
 a=np.load(p)['frames']
 rows.append(np.hstack([cv2.resize(x,(192,144)) for x in a[::len(a)//4][:4]]))
x=np.vstack(rows);print(x.mean(),x.max())
cv2.imwrite('samples4.jpg',cv2.convertScaleAbs(x,alpha=110/x.mean()))
c=json.load(open('outputs/gust-front-mvp-v3/config.json'))
f=c['dynamics']['field']
def probe(f):
 w=SpatialWind(f,np.random.SeedSequence([42,1]))
 print([round(float(np.mean([np.linalg.norm(w.sample([[0,0,1.5]],t,7,0)) for t in np.arange(i,i+1,.02)])),2) for i in range(4)])
probe(f)
f['gust_fronts'][0].update(speed_boost_m_s=.85,updraft_m_s=.65)
c.update(hz=60,preview_hz=60,preview_panel_width=640)
c['camera'].update(width=640,height=360)
probe(f)
(out/'control.json').write_text(json.dumps(c,indent=2))
f["gust_fronts"][0]["speed_boost_m_s"]=.6
f.update(eddy_advection_fraction=.85,eddy_current_xy_m_s=[7,0],turbulence_length_m=3.6,turbulence_period_s=2.4)
c['dynamics']['background_inflow'].update(replace_deposition=True,fraction=.82,height_range_m=[.17,3.4])
c['dust']['capacity']=5200
o=c['camera']['aerosol']
o.update(parcel_sigma_m=[.13,.052,.18],parcel_optical_depth=.047)
o['filaments'].update(length_m=.079,width_m=.008,peak_optical_depth=.13)
probe(f)
(out/'new.json').write_text(json.dumps(c,indent=2))

f["gust_fronts"]=json.load(open("outputs/gust-front-mvp-v3/config.json"))["dynamics"]["field"]["gust_fronts"]
(out/"strong.json").write_text(json.dumps(c,indent=2))
