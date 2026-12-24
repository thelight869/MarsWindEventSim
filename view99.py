from pathlib import Path
import subprocess,time,sys
import numpy as np,cv2 as cv
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg as ff
from functools import lru_cache
cv.setNumThreads(1)
out=Path('../../outputs')
root=Path('outputs/full99/pair01')
base=Path('outputs')
@lru_cache(None)
def font(n,b=False):
 return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold' if b else 'Regular')+'.ttc',n,index=2)
def draw(d,xy,s,n=18,c='#e0e6ec',bold=False,anchor='lm'):
 d.text(xy,s,fill=c,font=font(n,bold),anchor=anchor)
def encoder(name,wh):
 return subprocess.Popen(['ffmpeg','-loglevel','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s',wh,'-r','30','-i','-','-c:v','libx264','-threads','3','-crf','14','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(out/name)],stdin=subprocess.PIPE)
def close(p):
 p.stdin.close();assert p.wait()==0
 r=ff.read_frames(p.args[-1]);m=next(r);assert m['fps']==30 and sum(1 for _ in r)==300
 print(p.args[-1],m['size'],flush=True)
tags=['old','P','S']
names=['V9.8    原压力投影','V9.9 P    收敛压力投影','V9.9 S    收敛投影 + 持续供尘']
colors=['#c1c8d5','#94d6fa','#ffce89']
def heat(a):
 z=np.arcsinh(np.clip(a,0,1.6)/.04)/np.arcsinh(40.)
 return Image.fromarray(cv.applyColorMap(np.rint(z*255).astype('uint8'),cv.COLORMAP_INFERNO)[:,:,::-1])
def section(i):
 im=Image.new('RGB',(2048,1056),'#0d1720')
 d=ImageDraw.Draw(im)
 draw(d,(32,34),'三维消光场   /   水平与垂直剖面',28,'#ffffff',True)
 draw(d,(760,34),'←  名义风向     6.8 m/s    ·    180°     |     全域 80 × 40 × 12 m     ·     网格 0.125 m',21)
 draw(d,(2008,34),f'{i/30:6.3f} s',26,'#f8d594',True,'rm')
 for j,tag in enumerate(tags):
    path=root/('cuts-'+tag)/f'{i:03}.npz'
    for _ in range(3600):
        if path.exists():break
        time.sleep(.5)
    x=64+j*666
    draw(d,(x,86),names[j],23,colors[j],True)
    with np.load(path) as a:
        for y,k in [(132,'upper'),(500,'top'),(864,'side')]:
            im.paste(heat(a[k]),(x,y))
            if k=='side':
                for value in [-40,-20,0,20,40]:draw(d,(x+320+value*8,y+15+96),str(value),15,anchor='mm')
            else:
                for r in range(0,640,15):d.line((x+r,y+197,x+r+6,y+197),fill='#8deaff')
            caption={'upper':'高处俯视    z = 4.94 m','top':'近地俯视    z = 1.44 m','side':'垂直剖面    y = 5.31 m    ·    虚线位置'}[k]
            draw(d,(x,y-16),caption,17)
            if not j:
                for label,offset in ([('30',5),('10',160),('−10',313)] if k!='side' else [('10',6),('4',48),('−2',90)]):
                    draw(d,(x-10,y+offset),label,15,anchor='rm')
 draw(d,(32,1018),'世界坐标（m）    横轴 x     纵轴 y / z     |     离线 30 Hz    ·    原速    ·    无插帧    ·    种子 42',18)
 draw(d,(1130,1018),'消光系数（m⁻¹）    非线性色标',18)
 x0=1415
 im.paste(heat((.04*np.sinh(np.linspace(0,np.arcsinh(40),550)))[None,:]).resize((550,13)),(x0,1010))
 for q in [0,.05,.2,.5,1.6]:
    draw(d,(x0+550*np.arcsinh(q/.04)/np.arcsinh(40),1035),str(q) if q<1.6 else '≥1.6',15,anchor='mm')
 return im
def dual(versions,name):
 paths=[base/('volume'+s)/'gust_front/preview_frames' for s in ('F98high01','F99pair01P','F99pair01S')]
 p=encoder(name,'1280x'+str(432*len(versions)))
 for i in range(1,301):
    im=Image.new('RGB',(1280,432*len(versions)),'#0d1720');d=ImageDraw.Draw(im)
    for row,j in enumerate(versions):
        y=row*432
        with Image.open(paths[j]/f'{i:06}.png') as z:im.paste(z.crop((0,31,1280,391)),(0,y+40))
        draw(d,(14,y+19),names[j],20,colors[j],True)
        draw(d,(476,y+19),f'RGB   {i/30:6.3f} s',18)
        draw(d,(655,y+19),'IEBCS   /   线性 HDR 30 Hz    ·    显示窗 33.33 ms',18,'#a2dfff')
        draw(d,(1110,y+19),'ON  +',17,'#ff6868',True);draw(d,(1190,y+19),'OFF  −',17,'#68d6ff',True)
        draw(d,(14,y+415),'0.125 m    ·    6.8 m/s    ·    180°    ·    种子 42    ·    阈值 ±0.24',16)
        draw(d,(655,y+415),'独立三维场    /    离线回放    ·    RGB 30 Hz    ·    原速    ·    无插帧',16)
    p.stdin.write(im.tobytes())
    if i==150:im.save(root/(name+'.png'))
 close(p)
if __name__=='__main__':
 if sys.argv[1]=='section':
    p=encoder('V99-sections.mp4','2048x1056')
    for i in range(1,301):
        im=section(i);p.stdin.write(im.tobytes())
        if i in (30,150):im.save(root/f'section{i}.png')
        if i%30==0:print(i,flush=True)
    close(p)
 else:
    dual([0,2],'V99-old-new.mp4')
    dual([2],'V99-IEBCS.mp4')
    dual([1,2],'V99-supply.mp4')
