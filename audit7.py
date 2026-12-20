from compare5 import *
variants=models+['fine7']
def rgb(k):
 files=sorted((root/k/'gust_front/preview_frames').glob('*.png'))
 assert len(files)==241
 frames=[]
 for p in files:
  g=cv.imdecode(np.fromfile(p,np.uint8),0)[31:,:640]
  frames.append(cv.resize(g,(346,194),interpolation=cv.INTER_AREA))
 return np.array(frames,np.float32)
def temporal():
 with open(root/'continuity.csv','w',newline='') as f:
  writer=csv.writer(f);writer.writerow(['clip','y','p10','p50','p90','cv','lag1','low_fraction'])
  for k in ['beach']+variants:
   if k!='beach':x=rgb(k)
   for y in [108,145]:
    if k=='beach':a=np.loadtxt(root/f'beach-{y}.csv',delimiter=',',skiprows=1)[:,1]
    else:
     z=x[:,y:y+30,45:305].copy()
     z-=z.mean((1,2),keepdims=True)
     a=np.array([cv.GaussianBlur(b,(9,9),2).std() for b in z[6:-6]-(z[12:]+z[:-12])/2])
     np.savetxt(root/f'{k}-{y}.csv',np.c_[np.arange(6,235)/60,a],delimiter=',',header='time,rms',comments='')
    vals=[*np.percentile(a,[10,50,90]),np.std(a)/np.mean(a),np.corrcoef(a[1:],a[:-1])[0,1],np.mean(a<.25*np.median(a))]
    print(k,y,np.round(vals,3));writer.writerow([k,y,*vals])
def motion():
 sims=np.stack([read(k) for k in variants])
 tab=np.genfromtxt(root/'lag-comparison.csv',delimiter=',',names=True)
 assert np.all((sims[:,:,2]>=6)&(sims[:,:,2]<8))
 v=np.c_[tab['dx'],tab['dy']]
 idx=(tab['sim_second']*59+tab['sim_frame']).astype(int)
 b=sims[:,idx]
 assert np.all((tab['wind']>=6)&(tab['wind']<8))
 good=(tab['accepted']>0)&b[:,:,8].all(0)
 err=np.linalg.norm(b[:,:,4:6]-v,axis=2)
 score=1-err/np.maximum(1e-6,np.linalg.norm(v,axis=1)+np.linalg.norm(b[:,:,4:6],axis=2))
 for m in [tab['clip']<2000,tab['clip']>=2000]:
  z=m&good
  print('n',z.sum(),'scores',score[:,z].mean(1),'errors',err[:,z].mean(1))
  for k in np.unique(tab['clip'][z]):
   a=z&(tab['clip']==k)
   print(int(k),a.sum(),score[:,a].mean(1).round(3))
 score[:,~good]=np.nan
 out=np.column_stack([tab[n] for n in tab.dtype.names[:11]]+[b[-1,:,2],b[-1,:,4],b[-1,:,5]]+list(score))
 np.savetxt(root/'four-models.csv',out,delimiter=',',comments='',header=','.join(list(tab.dtype.names[:11])+['fine7_wind','fine7_dx','fine7_dy']+[k+'_score' for k in variants]))
 for k in variants:
  d=np.genfromtxt(root/k/'gust_front/dynamics_samples.csv',delimiter=',',names=True)
  a=d['sky_dust_fraction'];s=read(k)
  print(k,'sky',np.round([a.mean(),a.std(),a.min(),a.max()],3),'active',np.median(s[:,3]),'dx',np.median(s[s[:,-1]>0,4]))
def video():
 v=ff.write_frames(str(root/'fine7.mp4'),(1280,808),fps=30,codec='libx264',quality=8,pix_fmt_in='bgr24',macro_block_size=1)
 v.send(None)
 for n in range(1,241):
  frame=np.full((808,1280,3),18,np.uint8)
  for j,k in enumerate(['band6','fine7']):
   y=j*404
   p=root/k/'gust_front/preview_frames'/f'{n:06}.png'
   frame[y+44:y+404]=cv.imdecode(np.fromfile(p,np.uint8),1)[31:]
   label=['V6   /   upstream band','V7   /   finer dust'][j]
   cv.putText(frame,f'{label}     |    RGB                                   EVIS        {n/60:.2f} s      0.5x',(24,y+30),0,.72,(230,224,219),1,cv.LINE_AA)
  v.send(frame.tobytes())
  if n==110:cv.imwrite('fine-check.jpg',cv.resize(frame,(800,505)))
 v.close()
 r=ff.read_frames(str(root/'fine7.mp4'));next(r);assert sum(1 for _ in r)==240
if __name__=='__main__':
 temporal();motion();video()
