from v10common import *
from view99 import Image,ImageDraw,draw
im=Image.new('RGB',(1600,1050),'#0c1720');g=ImageDraw.Draw(im)
def put(x,y,s,n=22,c='#e1edf5',bold=False,a='lm'):draw(g,(x,y),s,n,c,bold,a)
put(50,52,'浓尘中的事件去了哪里？',36,'white',True)
put(50,105,'中央上部 128 × 80 像素    /    连续分箱 33.33 ms    /    灰色区域为 6.8–7.3 秒',22)
cols=['#b1bdcb','#77c6ff','#6ee0bc','#ffcd7d','#ff8787']
for j,(r,c) in enumerate(zip(rates,cols)):put(110+285*j,158,('V9.9   ' if r==30 else 'V10   ')+f'{r} Hz',22,c,True)
data=[]
for r in rates:
 a=np.genfromtxt(folder(r)/'denseLight1920.csv',names=True,delimiter=',')
 e,t=stream(r);x,y=e['x'],e['y'];tc=t[(x>=256)&(x<384)&(y>=25)&(y<105)]
 counts=np.diff(tc.searchsorted(np.rint(np.arange(301)*1e6/30),'right'))
 data.append((100*a['center'].reshape(300,64).mean(1),a['centerDelta'].reshape(300,64).sum(1),counts))
for j,name in enumerate(['遮蔽率（%）','每窗平均绝对对数亮度变化之和','区域内事件数']):
 y=238+253*j
 put(55,y-28,name,21)
 m=[100,.01,500][j]
 vals=np.stack([row[j][173:246] for row in data])
 m=np.ceil(vals.max()/m)*m
 x0=166;dx=18.5
 g.rectangle((x0+30*dx,y,x0+45*dx,y+166),'#2c3c4e')
 for i in range(4):
    h=y+166-166*i/3
    g.line((x0,h,x0+72*dx,h),'#3d4d5a');put(146,h,f'{m*i/3:.3g}',18,a='rm')
 for i in range(0,73,6):
    x=x0+dx*i
    g.line((x,y,x,y+166),'#314250')
    put(x,y+188,f'{5.8+i/30:.1f}',17,a='mm')
 for v,c in zip(vals,cols):g.line([(x0+k*dx,y+166-166*float(w)/m) for k,w in enumerate(v)],c,3)
put(56,1000,'横轴为模拟时间（秒）。曲线重叠表示结果接近。事件按原始时间戳统计，未丢弃视频抽样间隙中的事件。',21)
im.save(out/'V10-density.png')
