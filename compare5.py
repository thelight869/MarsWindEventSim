from lag5 import *
import imageio_ffmpeg as ff
models=['west4','near5','band6']
def read(k):
 return np.loadtxt(root/(k+'-lag.csv'),delimiter=',',skiprows=1)
def score():
 sims=[read(k) for k in models]
 rows=[]
 for p in sorted(root.glob('[12]???-lag.csv')):
  k=p.name.split('-')[0]
  a=read(k)
  for idx,r in enumerate(a):
   n=idx%236
   row=[int(k),*r[:7],r[-1],n//59,n%59]
   valid=r[-1] and all(s[n,-1] for s in sims)
   for sim in sims:
    s=sim[n]
    assert 6<=s[2]<8 and 6<=r[2]<8
    err=np.linalg.norm(s[4:6]-r[4:6])
    simval=1-err/max(1e-6,np.linalg.norm(s[4:6])+np.linalg.norm(r[4:6]))
    row.extend([s[2],s[4],s[5],err if valid else np.nan,simval if valid else np.nan])
   rows.append(row)
 cols='clip,second,frame,wind,min_active,dx,dy,ncc,accepted,sim_second,sim_frame'
 for k in models:cols+=','+','.join(k+'_'+f for f in ['wind','dx','dy','err','score'])
 x=np.array(rows)
 np.savetxt(root/'lag-comparison.csv',x,delimiter=',',header=cols,comments='',fmt='%.8f')
 for mask in [x[:,0]<2000,x[:,0]>=2000]:
  a=x[mask];b=a[np.isfinite(a[:,-1])]
  print(len(a),a[:,8].sum(),len(b),np.median(b[:,5:7],0),b[:,[14,15,19,20,24,25]].mean(0))
  for k in np.unique(b[:,0]):
   z=b[b[:,0]==k];print(int(k),len(z),z[:,[15,20,25]].mean(0).round(3))
 for k,s in zip(models,sims):
  d=np.genfromtxt(root/k/'gust_front/dynamics_samples.csv',delimiter=',',names=True)
  a=d['sky_dust_fraction']
  print(k,s[:,-1].sum(),np.median(s[:,3]),np.median(s[s[:,-1]>0,4]),a.min(),a.mean(),a.max(),np.std(a))
def panel(img,title):
 a=np.zeros((318,960,3),np.uint8)+20
 a[48:]=cv.resize(img,(960,270),interpolation=cv.INTER_AREA)
 cv.putText(a,title,(16,32),cv.FONT_HERSHEY_SIMPLEX,.71,(225,227,233),1,cv.LINE_AA)
 return a
def video():
 keys=['1152','1125','1156','1157']
 movie=ff.write_frames(str(root/'flow.mp4'),(960,954),fps=60,codec='libx264',quality=8,pix_fmt_in='bgr24',macro_block_size=1)
 movie.send(None)
 for j,k in enumerate(keys):
  ref=read(k).reshape(-1,59,9)
  q=int(np.argmax(ref[:,:,-1].sum(1)))
  s=ref[q,0,0]
  dat=np.load(root/(k+'.npz'))
  d=dv.io.MonoCameraRecording(str(Path(__import__('os').environ['MARS_AEDAT_ROOT'])/str(dat['source'])))
  rgb=[];ev=[]
  while d.isRunning():
   packet=d.getNextFrame()
   if packet is None:break
   t=packet.timestamp/1e6
   if t>s+.55:break
   if t>=s-.55:rgb.append((t,packet.image.copy()[33:227]))
  d=dv.io.MonoCameraRecording(str(Path(__import__('os').environ['MARS_AEDAT_ROOT'])/str(dat['source'])))
  while d.isRunning():
   e=d.getNextEventBatch()
   if e is None or not len(e):continue
   b=e.numpy()
   if b['timestamp'][-1]/1e6<s-.5:continue
   ev.append(b.copy())
   if b['timestamp'][-1]/1e6>s+.5:break
  b=np.concatenate(ev); t=(b['timestamp']/1e6-s+.5)*60
  gain=min(3,98/np.mean(rgb[0][1]))
  for i in range(60):
   g=cv.convertScaleAbs(min(rgb,key=lambda z:abs(z[0]-(s-.5+i/60)))[1],alpha=gain)
   a=b[(t>=i)&(t<i+1)]
   h=np.zeros((260,346,3),np.uint8)
   h[a['y'],a['x']]=np.where(a['polarity'][:,None]>0,[0,0,255],[255,255,0])
   panels=[panel(np.hstack([g,h[33:227]]),f'APS + events    /    {k}     {ref[q,0,2]:.2f} m/s    |    16.7 ms bins    |    APS gain {gain:.1f}x')]
   for m,label in [('west4','V4    /    reversed flow'),(models[-1],'V6    /    upstream band')]:
    n=60*j+i
    p=root/m/'gust_front/preview_frames'/f'{n+1:06}.png'
    img=cv.imdecode(np.fromfile(p,np.uint8),1)[31:]
    panels.append(panel(img,f'{label}     {read(m)[59*j,2]:.2f} m/s     |    RGB + EVIS     {n/60:.2f} s'))
   frame=np.vstack(panels)
   movie.send(frame.tobytes())
   if i==30:cv.imwrite(f'flow-{k}.jpg',frame)
 movie.close()
 v=ff.read_frames(str(root/'flow.mp4'));next(v);assert sum(1 for _ in v)==240
if __name__=='__main__':
 score()
 video()
