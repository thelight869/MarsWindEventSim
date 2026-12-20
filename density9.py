from export8 import *
from src.aerosol import AerosolOptics
from src.events import srgb_to_linear
import json,csv
out=Path('outputs/density9')
out.mkdir(exist_ok=True,parents=True)
def inspect(name):
 d=Path('outputs')/name/'gust_front'
 bg=np.load(d/'background.npz')
 depth=bg['depth']; camera=json.load(open(d/'camera_config.json',encoding='utf-8-sig'))
 opt=AerosolOptics(camera,camera['aerosol']);opt.set_view(bg['eye'],bg['basis'])
 sky=(depth>=4000)|(depth<=0)|~np.isfinite(depth)
 dist=depth/opt.sky_rays[...,2]
 limits=np.percentile(dist[~sky],[100/3,200/3])
 print(name,limits,flush=True)
 masks={key:(~sky)&(np.searchsorted(limits,dist)==i) for i,key in enumerate(['near','mid','far'])}
 masks['sky']=sky
 for key,l,r,t,b in [('ridge',100,294,116,158),('rock',320,420,174,245)]:
  m=np.zeros_like(sky);m[t:b,l:r]=1;masks[key]=m
 rgb,hdr=bg['rgb'],bg['hdr']
 data={};truth=[];errors=[]
 with open(out/(name+'-depth.csv'),'w',newline='') as f:
  w=csv.writer(f);w.writerow('frame zone distance1 distance2 tau10 tau50 tau90 T10 T50 T90 contrast fraction_T_below_60pct'.split())
  for n in range(211):
   tau=np.load(d/'optical_depth'/f'{n:06d}.npy').astype('f')
   original=np.array(Image.open(d/'preview_frames'/f'{n:06d}.png'))[31:,:640,:3]
   for scale in ([1.,.8,1.2] if name=='volume83' else [1.]):
    opt.opacity=lambda *args:-np.expm1(-scale*tau)
    frame,_=opt.composite(rgb,hdr.copy(),depth,[1],None)
    if scale==1:
     diff=np.abs(frame.astype(int)-original)
     errors.append([diff.mean(),diff.max()])
     assert diff.max()<=1,(n,diff.max())
     frame=original
    y=frame.astype('f')@np.array([.2126,.7152,.0722],'f')
    if scale==1:
     for k,m in masks.items():
      q=np.percentile(tau[m],[10,50,90])
      w.writerow([n,k,*limits,*q,*np.exp(-q[::-1]),np.ptp(np.percentile(y[m],[5,95])),np.mean(tau[m]>-np.log(.6))])
    z=cv.resize(y[150:330,20:620],(400,180),interpolation=cv.INTER_AREA)
    detail=(z-cv.GaussianBlur(z,(13,13),2)).reshape(9,20,20,20).std((1,3))
    data.setdefault(scale,[]).append([detail,*[np.ptp(np.percentile(y[masks[k]],[5,95])) for k in ['ridge','rock']]])
 print('replay',np.mean(errors,0),np.max(errors,0),flush=True)
 ref=np.genfromtxt('docs/storm-reference/phase-frames.csv',delimiter=',',names=True)[np.rint(np.linspace(0,162,211)).astype(int)]
 with open(out/(name+'-errors.csv'),'w',newline='') as f:
  w=csv.writer(f);w.writerow('scale phase metric p50 p90 worst_frame'.split())
  for scale,rows in data.items():
   z,r,b=map(np.array,zip(*rows));base=np.median(z[:20],0)
   ok=base>=2
   values={'ridge':r/np.median(r[:20]),'rock':b/np.median(b[:20])}
   for loss,key in [(.3,'area30'),(.4,'area'),(.5,'area50')]:
    values[key]=(z[:,ok]<=base[ok]*(1-loss)).mean(1)
   scores=[]
   for j in range(1,8):
    idx=np.flatnonzero(ref['phase']==j)
    for key,u in values.items():
     err=100*abs(u[idx]-ref[key][idx]);w.writerow([scale,j,key,*np.percentile(err,[50,90]),idx[err.argmax()]])
     if (key=='area' and j in [2,5,6]) or (key=='ridge' and j in [3,4]) or (key=='rock' and j in [6,7]):scores.append(np.median(err))
   print(scale,np.round(scores,2))
if __name__=='__main__':inspect(sys.argv[1])
