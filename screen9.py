from sweep9 import *
from src.aerosol import linear_to_rgb
opts=json.loads((out/'options.json').read_text())
bg=np.load('outputs/volume83/gust_front/background.npz')
cam=c['camera']
opt=AerosolOptics(cam,cam['aerosol'])
opt.set_view(bg['eye'],bg['basis'])
depth=bg['depth']
sky=~np.isfinite(depth)|(depth<=0)|(depth>=4000)
display=srgb_to_linear(bg['rgb']);display[sky]=opt.sky_background[sky]
def measure(tau):
 z=display+(opt.tint-display)*(-np.expm1(-tau))[...,None]
 gray=z@np.array([.2126,.7152,.0722],'f')
 y=linear_to_rgb((gray[...,None]+opt.saturation*(z-gray[...,None]))*opt.exposure).astype('f')@np.array([.2126,.7152,.0722],'f')
 g=cv.resize(y[150:330,20:620],(400,180),interpolation=cv.INTER_AREA)
 detail=(g-cv.GaussianBlur(g,(13,13),2)).reshape(9,20,20,20).std((1,3))
 return [detail,np.ptp(np.percentile(y[116:158,100:294],[5,95])),np.ptp(np.percentile(y[174:245,320:420],[5,95]))]
def run():
 import copy
 v=domain(base)
 vs={}
 for k,cfg in opts.items():
  a=copy.copy(v);a.c=v.c.copy();a.cfg=dict(cfg,stride=8);vs[k]=a
 rows={k:[] for k in opts}
 for n in range(211):
  if v.time-v.last>=.09999:v.refresh(6.8,180)
  for k,a in vs.items():
   a.v,a.faces,a.last,a.controls=v.v,v.faces,v.last,v.controls
   a.step(1/30 if n else 0,6.8,180,1)
   if n%5==0:
    a.ray_cache=v.ray_cache
    tau=a.integrate(opt,depth)
    v.ray_cache=a.ray_cache
    rows[k].append(measure(tau*a.weight))
  v.time=a.time
  if n%50==0:print(n,flush=True)
 with open(out/('flank.csv' if sys.argv[0].endswith('flank9.py') else 'layered.csv' if '0' in opts else 'sweep.csv'),'w',newline='') as f:
  w=csv.writer(f);w.writerow(['key','inflow','frame','area','ridge','rock'])
  for k,a in vs.items():
   z,r,b=map(np.array,zip(*rows[k]));d=np.median(z[:4],0)
   vals=np.c_[(z[:,d>=2]<=.6*d[d>=2]).mean(1),r/np.median(r[:4]),b/np.median(b[:4])]
   for j,u in enumerate(vals):w.writerow([k,a.added,5*j,*u])
   print(k,round(a.added,2),np.round(vals[[16,24,27,33,40],[0,1,0,2,2]],2))
if __name__=='__main__':run()
