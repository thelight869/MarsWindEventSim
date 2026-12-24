from hf02metrics import *
from hf02rgb import times
from view99 import Image,ImageDraw,draw,out,subprocess
from src.events import event_image
import sys
colors=['#87cafd','#84dfc6','#ffcb82']
size=(1920,1224)
def base(slow):
 img=Image.new('RGB',size,'#0c1720');g=ImageDraw.Draw(img)
 def put(x,y,s,n=23,col='#dceaf1',b=False):draw(g,(x,y),s,n,col,b)
 put(24,28,'V9.9 S   /   IEBCS     ·     120 FPS',26,'white',True)
 put(24,66,'0.12×  连续 1 ms 观察' if slow else '1×  原速采样',22,'#94edcb')
 put(24,116,'RGB   /   1920 Hz 光学序列',24,'white',True)
 put(24,556,'左列事件图累积 5 ms，右列累积 1 ms。',23)
 put(24,601,'红点  ON  增亮',22,'#ff8986');put(300,601,'青点  OFF  变暗',22,'#7ad9ff')
 put(24,650,'时间轴    /    过去 50 ms 的事件数',25,'white',True)
 put(24,687,'每格 1 ms，三行共用纵轴，最右格为当前窗口。',20)
 for h,r in enumerate(rates):
    put(22,764+112*h,f'{r} Hz',21,colors[h],True)
    for x,w in [(640,5),(1280,1)]:
        y=408*h
        put(x+15,y+24,f'{r} Hz    /    {w} ms',24,colors[h],True)
        g.rectangle((x,y+48,x+639,y+407),fill='#101010')
 put(24,1067,'0.125 m    ·    6.8 m/s    ·    阈值 ±0.24',22)
 put(24,1110,'三维输运每步投影    /    无 RGB 插帧',21)
 put(24,1151,'RGB 取最近样本，5 ms 窗口重叠。' if slow else '每 8.33 ms 显示最近一段，窗口之间有间隔。',20)
 put(24,1191,'片段   2.7–3.3 s   /   6.7–7.3 s' if slow else '连续 10 秒    /    640 × 360 原生像素',20)
 return img
def render(slow,events):
 template=base(slow)
 filename='HF2-slow' if slow else 'HF2-real'
 p=subprocess.Popen(['ffmpeg','-loglevel','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1224','-r','120','-i','-','-c:v','libx264','-preset','veryfast','-threads','5','-crf','14','-pix_fmt','yuv420p','-movflags','+faststart',str(out/(filename+'.mp4'))],stdin=subprocess.PIPE)
 for n,t in enumerate(times(slow)):
    im=template.copy();dr=ImageDraw.Draw(im)
    j=round(t*1920/1e6)
    with Image.open(d/'rgb'/f'{j}.png') as rgb:im.paste(rgb,(0,150))
    draw(dr,(375,115),f't = {t/1e6:8.5f} s',25,'#ffd297',True)
    H=[]
    for h,(e,tt) in enumerate(events):
        ix=np.searchsorted(tt,t+np.arange(-50,1)*1000,side='right')
        H.append(np.diff(ix))
        for x,w in [(640,5),(1280,1)]:
            z=e[ix[-1-w]:ix[-1]]
            if len(z):im.paste(Image.fromarray(event_image(z,(360,640))),(x,h*408+48))
            draw(dr,(x+413,h*408+24),f'{len(z):6,} 事件',22,'#e3edf6')
    peak=max(1,np.max(H))
    for h,row in enumerate(H):
        y=808+112*h
        dr.line((141,y,591,y),'#364655')
        for k,v in enumerate(row):
            if v:dr.rectangle((142+9*k,y-max(1,round(85*v/peak)),148+9*k,y-1),colors[h])
    if t in (3000000,7000000) and not slow:im.save(out/f'HF2-{t//1000000}s.png')
    p.stdin.write(im.tobytes())
    if n%200==0:print(filename,n,flush=True)
 p.stdin.close();assert p.wait()==0
if __name__=='__main__':
 es=[get(r) for r in rates];events=[(e,e['t'].copy()) for e in es]
 render(bool(int(sys.argv[1])),events)
