from screen9 import *
def validate(seed,h,side):
 cfg=json.load(open('configs/volume91.json'))['volume']
 qa=domain(dict(base,cell=h,stride=8),seed)
 qb=domain(dict(cfg,cell=h,stride=8),seed)
 camera=opt
 if side:
  camera=AerosolOptics(cam,cam['aerosol'])
  camera.set_view(bg['eye']+np.array([1.,0,0]),bg['basis'])
 screen=np.full((360,640),np.inf,dtype='f') if side else depth
 record=[]
 for i in range(211):
  dt=1/30 if i else 0
  qa.step(dt,6.8,180,1)
  qb.v,qb.last,qb.controls,qb.faces=qa.v,qa.last,qa.controls,qa.faces
  qb.step(dt,6.8,180,1)
  if i%5==0:
   for j,v in enumerate((qa,qb)):
    v.ray_cache=qa.ray_cache
    tau=v.integrate(camera,screen)*v.weight
    record.append([i,j,v.added,v.lost,v.c.sum(dtype=float)*h**3,*np.percentile(tau,[10,50,90]),(tau>.51).mean(),np.exp(-tau[174:245,320:420]).mean()])
    assert v.c.min()>=0
 print(seed,h,side,qa.added,qb.added,flush=True)
 np.savetxt(out/f'check-{seed}-{h}-{side}.csv',record,delimiter=',',header='frame,model,in,out,inventory,t10,t50,t90,coverage,roi_transmission',comments='')
if __name__=='__main__':
 for seed,h,side in [(42,.25,0),(17,.25,0),(83,.25,0),(42,.25,1),(42,.125,0)]:validate(seed,h,side)
