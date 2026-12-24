from view99 import draw,Image,ImageDraw,encoder,close,out
from hfStats import *
from src.events import EVENT_DTYPE,event_image
rates=[30,120,240,480]
colors=['#adbccc','#7fcaff','#7de3bd','#ffca76']
def video(slow):
 import analyze96 as r
 ev=[]
 for rate in rates:
    x,y,t,p=get(rate);e=np.empty(len(t),EVENT_DTYPE)
    e['x'],e['y'],e['t'],e['p']=x,y,t,p
    ev.append(e)
 enc=encoder('HF-5ms.mp4' if slow else 'HF-33ms.mp4','1920x936')
 base=Path('outputs/volumeF99pair01S/gust_front/rgb')
 last=None
 for k in range(1,301):
    t=6000000+k*5000 if slow else round(k*1e6/30);u=t-5000 if slow else round((k-1)*1e6/30)
    im=Image.new('RGB',(1920,936),'#0c1720');dr=ImageDraw.Draw(im)
    draw(dr,(22,33),f'V9.9 S    /    IEBCS      {t/1e6:.4f} s      '+('5 ms 窗    ·    0.15×' if slow else '33.33 ms 窗    ·    原速'),28,'white',True)
    draw(dr,(1130,33),'0.125 m     ·     640 × 360     ·     阈值 ±0.24     ·     正 / 红     负 / 青',22)
    j=round(t*480/1e6);i=(j+15)//16
    if slow:
        if last!=i:arr=np.load(d/f'{i:03}.npy');last=i
        a=-np.expm1(-arr[(j-1)%16]);r.op.opacity=lambda *args:a
        rgb=Image.fromarray(r.op.composite(r.rgb,r.hdr.copy(),r.depth,[1],None)[0])
    else:rgb=Image.open(base/f'{i:06}.png')
    im.paste(rgb,(0,120));draw(dr,(16,96),'RGB    /    同一三维场',22,'white',True)
    for h,e in enumerate(ev):
        x0=640*((h%2)+1);y0=120+408*(h//2)
        l,b=np.searchsorted(e['t'],[u,t],side='right');z=e[l:b]
        im.paste(Image.fromarray(event_image(z,(360,640))),(x0,y0))
        draw(dr,(x0+16,y0-24),f'{rates[h]} Hz       {b-l:,} 事件',23,colors[h],True)
    draw(dr,(18,505),'最近 33.33 ms 内的事件分布   /   各行独立归一化',21)
    for h,e in enumerate(ev):
        Y=535+84*h
        draw(dr,(15,Y+27),f'{rates[h]} Hz',20,colors[h])
        l,b=np.searchsorted(e['t'],[t-33333,t],side='right')
        H=np.histogram(e['t'][l:b],bins=100,range=(t-33333,t))[0]
        dr.line((110,Y+61,610,Y+61),'#516572')
        for a,n in enumerate(H):
            if n:dr.rectangle((110+5*a,Y+60-round(58*n/H.max()),113+5*a,Y+60),colors[h])
    draw(dr,(18,913),'三维输运子步光学厚度线性对时    ·    无 RGB 插帧    ·    '+('RGB 取最近 480 Hz 样本' if slow else 'RGB 取原版 30 Hz 画面'),19)
    enc.stdin.write(im.tobytes())
    if t==7000000:im.save(out/('HF-7s-short.png' if slow else 'HF-7s.png'))
 close(enc)
if __name__=='__main__':video(False);video(True)
