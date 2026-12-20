from motion4 import *
def read(k):
 return np.loadtxt(out/(k+'.csv'),delimiter=',',skiprows=1)
def compare():
 with open(out/'match.csv','w',newline='') as f:
  wr=csv.writer(f);wr.writerow(['clip','frame','time','wind','dx60','dy60','control_frame','control_wind','control_error_px','control_similarity','new_frame','new_wind','new_error_px','new_similarity'])
  for file in sorted(out.glob('1???.npz')):
   k=file.stem
   x=read(k); scores=[]
   for row in x:
    if not 6<=row[3]<8:continue
    result=[k,*row[[0,1,3,7,8]]]
    for m in ['control','new']:
     sim=read(m)
     b=sim[np.argmin(abs(sim[:,1]-row[1]))]
     assert 6<=b[3]<8
     err=np.linalg.norm(row[7:9]-b[7:9])
     score=1-err/max(1e-6,np.linalg.norm(row[7:9])+np.linalg.norm(b[7:9]))
     result.extend([b[0],b[3],err,score])
    wr.writerow(result);scores.append(result)
   z=np.array(scores,float)
   if len(z) and np.isfinite(z[:,4]).any():print(k,len(z),np.isfinite(z[:,4]).sum(),np.nanmean(z[:,[8,9,12,13]],0))
def movie():
 for keys,name in [(['control','new'],'matched'),(['v3','strong'],'gust')]:
  arrays=[]
  for k in keys:
   root=out/k if k!='v3' else out.parent/'gust-front-mvp-v3/capture'
   d=root/'gust_front'
   a=np.genfromtxt(d/'dynamics_samples.csv',delimiter=',',names=True)
   v=a['sky_dust_fraction'][(a['t_us']>=2000000)&(a['t_us']<=3000000)]
   print(k, v.min(),v.mean(),v.max(),a['deposited'].sum())
   arrays.append((sorted((d/'preview_frames').glob('*.png')),a))
  writer=ff.write_frames(str(out/(name+'.mp4')),(1280,824),fps=60,codec='libx264',quality=8,pix_fmt_in='bgr24',macro_block_size=1)
  writer.send(None)
  for n in range(240):
   canvas=np.zeros((824,1280,3),np.uint8)+19
   for j,(files,a) in enumerate(arrays):
    p=files[n*(len(files)-1)//240];r=a[n*(len(a)-1)//240]
    im=cv.resize(cv.imdecode(np.fromfile(p,np.uint8),1)[31:],(1280,360),interpolation=cv.INTER_AREA)
    y=j*412;canvas[y+52:y+412]=im
    label=['V3  /  RGB','V4  /  RGB'][j]
    cv.putText(canvas,f'{label}      {n/60:.2f} s       Sky coverage  {100*r["sky_dust_fraction"]:.1f}%',(20,y+34),0,.72,(222,228,240),1,cv.LINE_AA)
    cv.putText(canvas,'EVIS    /    ON +    OFF -',(664,y+34),0,.68,(197,214,235),1,cv.LINE_AA)
   writer.send(canvas.tobytes())
  writer.close()
  reader=ff.read_frames(str(out/(name+'.mp4')));next(reader);assert sum(1 for _ in reader)==240
if __name__=='__main__':
 compare()
 x,t,u=data('strong');assert len(x)==241
 measure(x,t,u,'strong')
 movie()
