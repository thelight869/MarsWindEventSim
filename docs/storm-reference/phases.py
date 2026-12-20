from pathlib import Path
import sys, csv, itertools

import cv2 as cv,numpy as np,imageio_ffmpeg as ff
p=Path(__file__).parent
v=ff.read_frames(sys.argv[1]);meta=next(v)
assert meta['size']==(440,758) and meta['fps']==30
x=np.array([np.frombuffer(b,'u1').reshape(758,440,3) for b in v])
y=x[:163].astype('f')@np.array([.2126,.7152,.0722],'f')
assert np.abs(np.diff(x[:,100:550,12:410].astype('f'),axis=0)).mean((1,2,3)).argmax()==162
a=np.loadtxt(p/'rgb.csv',delimiter=',',skiprows=1)
assert np.allclose(y[:,145:280,32:390].mean((1,2)),a[:,2],atol=.002)
rat=a[:,[2,5,9,11]]/np.median(a[:30,[2,5,9,11]],axis=0)
def first(z,t):
 return next(i for i in range(159) if (z[i:i+5]<=t).all())
edges=[0,first(-a[:,7]/np.median(a[:30,7]),-1.4),first(rat[:,1],.8),first(rat[:,1],.5),first(rat[:,2],.8),first(rat[:,3],.8),first(rat[:,3],.5),163]
print(edges);assert np.all(np.diff(edges)>0)
def grid(z):return z.reshape(163,9,20,20,20).transpose(0,1,3,2,4)
g=y[:,350:530,20:420]
smooth=np.array([cv.GaussianBlur(i,(13,13),2) for i in g])
detail=grid(g-smooth).std((3,4))
base=np.median(detail[:30],axis=0)
ok=base>=2
loss=1-detail/np.maximum(.001,base)
print('usable',ok.sum(),ok.sum(1))
def metrics(mask):
 n,_,stats,_=cv.connectedComponentsWithStats(mask.astype('uint8'),connectivity=4)
 if n<2:return [0,np.nan,0]
 r=stats[1:][stats[1:,4].argmax()]
 return [mask.sum()/ok.sum(),r[4]/mask.sum(),r[2]/20]
m=np.array([[*metrics((z>=.4)&ok),*((z[ok]>=t).mean() for t in [.3,.5])] for z in loss])
with open(p/'phase-frames.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow('frame time phase sky ridge small rock area connected width area30 area50'.split())
 for i in range(163):w.writerow([i,i/30,np.searchsorted(edges,i,side='right'),*rat[i],*m[i]])
with open(p/'phase-bands.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow('phase start_frame end_frame metric p10 median p90 start end'.split())
 for j,(l,h) in enumerate(zip(edges,edges[1:])):
  z=np.c_[rat,m][l:h]
  print(j+1,np.round(np.median(z,0)*100,1),np.percentile(z[:,4],[10,90]).round(3))
  for name,col in zip('sky ridge small rock area connected width area30 area50'.split(),z.T):
   w.writerow([j+1,l,h-1,name,*(np.nanpercentile(col,[10,50,90]) if np.isfinite(col).any() else [np.nan]*3),col[0],col[-1]])
print('base',m[:30,0].max())

from PIL import Image, ImageDraw, ImageFont
img=Image.new('RGB',(1250,730),'#141d26')
d=ImageDraw.Draw(img)
def label(x,y,t,size=18,c='#eeeeee'):
 d.text((x,y),t,font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',size),fill=c)
label(25,12,'沙暴推进  |  地表纹理衰减与远近景反差',28)
for j,(l,h) in enumerate(zip(edges,edges[1:])):
 k=(l+h)//2
 img.paste(Image.fromarray(x[k,150:550,20:420]).resize((168,168)),(24+173*j,66))
 label(25+173*j,239,f'{j+1}    {k/30:.2f} s')
 xx=74+7*l
 d.rectangle((xx,300,xx+7*(h-l)-1,624),fill=['#202e3b','#293a46'][j%2])
 label(xx+6,302,str(j+1),15)
 label(xx-12,634,f'{l/30:.2f}',15)
for j in range(5):
 yy=622-67*j
 d.line((74,yy,1214,yy),fill='#405362')
 label(17,yy-12,str(25*j)+'%',15)
for z,c,name,xx in [(m[:,0],'#ffb260','纹理显著衰减格占比',50),(rat[:,1],'#79d6ea','远山反差保留率',410),(rat[:,3],'#e5a6ee','大石反差保留率',760)]:
 d.line([(74+i*7,622-268*float(v)) for i,v in enumerate(z)],fill=c,width=4)
 label(xx,679,name,20,c)
img.save(p/'phases.png')
for l,h in zip(edges,edges[1:]):
 b=m[l:h];print(l,h-1,np.round(100*b[[0,-1],0]),round(100*((b[:,0]>=.6)&(b[:,1]>=.8)&(b[:,2]>=.75)).mean(),1))
