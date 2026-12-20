from lag5 import *
import imageio_ffmpeg as ff
sim=np.vstack([x for s,u,x in pairs('fine7')])
writer=ff.write_frames(str(root/'bursts.mp4'),(1384,470),fps=15,codec='libx264',quality=8,pix_fmt_in='bgr24',macro_block_size=1)
writer.send(None)
def draw(im,text,x,y):
 cv.putText(im,text,(x,y),0,.68,(225,225,225),1,cv.LINE_AA)
with open(root/'bursts.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['clip','second','bin','speed','source','pixels','right_third','isolated','largest'])
 for j,k in enumerate(['1125','1152','1156']):
  s,u,a=max(pairs(k),key=lambda x:x[2].sum())
  for i in range(60):
   im=np.full((470,1384,3),21,np.uint8)
   for h,g in enumerate([a[i],sim[j*60+i]]):
    x=h*692
    pixels=np.zeros((194,346,3),np.uint8)
    pixels[g[:,:,0]>0]=[255,255,0]; pixels[g[:,:,1]>0]=[0,0,255]
    im[42:430,x:x+692]=cv.resize(pixels,(692,388),interpolation=cv.INTER_NEAREST)
    mask=g.max(2).astype(np.uint8)
    sizes=cv.connectedComponentsWithStats(mask)[2][1:,4]
    n=int(mask.sum());r=int(mask[:,231:].sum())
    label='V7  /  EVIS' if h else f'AEDAT4  /  {k}'
    speed=[6.48,6.69,6.89][j] if h else u
    draw(im,f'{label}    {speed:.2f} m/s      {i+1:02d}/60',x+16,29)
    draw(im,f'{n} pixels      right third {r}      largest group {max(sizes,default=0)}',x+16,458)
    w.writerow([k,s,i,speed,label,n,r,sum(sizes==1),max(sizes,default=0)])
   writer.send(im.tobytes())
writer.close()
v=ff.read_frames(str(root/'bursts.mp4'));print(next(v));assert sum(1 for _ in v)==180
