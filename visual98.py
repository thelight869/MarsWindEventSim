import sys,subprocess,csv
from pathlib import Path
import numpy as np,cv2 as cv
from PIL import Image,ImageDraw,ImageFont
from src.events import EVENT_DTYPE,event_image
from benchmark_dust import score
from imageio_ffmpeg import read_frames
cv.setNumThreads(1)
name=sys.argv[1]
tag='F98'+name
h={'fine01':.25,'high01':.125}[name]
d=Path('outputs')/('volume'+tag)/'gust_front'
out=Path('../../outputs')
depth=np.load('outputs/volume92/gust_front/background.npz')['depth']
sky=~np.isfinite(depth)|(depth<=0)|(depth>=4000)
streams={}
for k in ('IEBCS','EVIS'):
 with np.load(d/(k+'.npz')) as z:
    e=np.empty(len(z['t']),EVENT_DTYPE)
    for f in 'xytp':e[f]=z[f]
    streams[k]=e
def windows(e,n):
 idx=np.searchsorted(e['t'],np.rint(np.linspace(0,1e7,n+1)),side='right')
 return [e[a:b] for a,b in zip(idx,idx[1:])]
def stats(e):
 if not len(e):return [0,0,np.nan,np.nan]
 m=np.zeros((194,346),'uint8')
 m[(e['y']*194./360).astype(int),(e['x']*346./640).astype(int)]=1
 c=cv.connectedComponentsWithStats(m,connectivity=8)[2][1:,4]
 n=int(m.sum())
 return [len(e),n,(c==1).sum()/n,c.max()/n]
with (d/'metrics.csv').open('w') as f:
 w=csv.writer(f);w.writerow('model,ms,events,on,off,unique_t,windows,empty,iso_nonempty,largest_nonempty,n500,iso500,largest500,paired_n,iso_paired,largest_paired'.split(','))
 for n in (10000,2000,1000,300):
    q={k:np.array([stats(x) for x in windows(e,n)]) for k,e in streams.items()}
    sel={k:(a[:,1]>=500)&(a[:,1]<1500) for k,a in q.items()}
    both=sel['EVIS']&sel['IEBCS']
    for k,a in q.items():
        e=streams[k]
        med=lambda b:np.nanmedian(b[:,2:],0) if len(b) else [np.nan,np.nan]
        row=[k,10000/n,len(e),int((e['p']>0).sum()),int((e['p']<0).sum()),len(np.unique(e['t'])),n,int((a[:,1]==0).sum()),*med(a),int(sel[k].sum()),*med(a[sel[k]]),int(both.sum()),*med(a[both])]
        w.writerow(row)
        if n==300:
            print(row,flush=True)
            np.savetxt(d/(k+'-frames.csv'),a,delimiter=',',header='events,active,isolated,largest',comments='')
def writer(p,height):
    return subprocess.Popen(['ffmpeg','-loglevel','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s',f'1280x{height}','-r','30','-i','-','-c:v','libx264','-threads','3','-preset','veryfast','-crf','13','-pix_fmt','yuv420p','-movflags','+faststart',str(p)],stdin=subprocess.PIPE)
frames={k:[e[:0]]+windows(e,300) for k,e in streams.items()}
paths=[out/f'Full98-{h}m-IEBCS.mp4',out/f'Full98-{h}m-comparison.mp4']
enc=[writer(paths[0],432),writer(paths[1],864)]
(d/'preview_frames').mkdir(exist_ok=True)
fonts=[ImageFont.truetype('DejaVuSans.ttf',i) for i in (15,18)]
rows=[]
for i in range(301):
    rgb=Image.open(d/'rgb'/f'{i:06}.png').convert('RGB')
    tau=np.load(d/'optical_depth'/f'{i:06}.npy')
    rows.append([i,-np.expm1(-tau[sky]).mean(),len(frames['IEBCS'][i])])
    im=Image.new('RGB',(1280,864),'#101820')
    draw=ImageDraw.Draw(im)
    for y,k in [(0,'IEBCS'),(432,'EVIS')]:
        e=frames[k][i]
        im.paste(rgb,(0,y+40))
        im.paste(Image.fromarray(event_image(e,(360,640))),(640,y+40))
        draw.text((14,y+8),f'V9.8   /   Standalone volume    {h} m     |     RGB 30 Hz    {i/30:.3f} s',fill='#ffca8a',font=fonts[1])
        draw.text((655,y+8),f'{k}     30 Hz HDR    /    33.33 ms      {len(e):,} events',fill='#a4eaff',font=fonts[1])
        draw.text((14,y+405),'Offline    /    1x    /    no frame interpolation    /    80 × 40 × 12 m',font=fonts[0],fill='#e0e5ef')
        draw.text((655,y+405),'6.8 m/s   180°   seed 42    threshold ±0.24',font=fonts[0],fill='#e0e5ef')
        draw.text((1060,y+405),'ON +',fill='#ff6464',font=fonts[0]);draw.text((1150,y+405),'OFF −',fill='#67d5ff',font=fonts[0])
    im.crop((0,9,1280,400)).save(d/'preview_frames'/f'{i:06}.png',compress_level=1)
    if i:
        enc[0].stdin.write(im.crop((0,0,1280,432)).tobytes())
        enc[1].stdin.write(im.tobytes())
for p,path in zip(enc,paths):
 p.stdin.close();assert p.wait()==0
 r=read_frames(str(path));m=next(r);assert m['fps']==30 and sum(1 for _ in r)==300
 print(path,m['size'],flush=True)
np.savetxt(d/'replay.csv',rows,delimiter=',',header='frame,sky_mean_opacity,events',comments='')
score(tag)
