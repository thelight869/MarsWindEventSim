from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import sys
base=Path('outputs')/sys.argv[1]
def load(p):
    return np.genfromtxt(p,delimiter=',',names=True)
r=load('docs/storm-reference/phase-frames.csv')
s=load(base/'progress.csv')
img=Image.new('RGB',(1240,988),'#141d26')
d=ImageDraw.Draw(img)
def label(x,y,t,size=18,c='#eeeeee'):
    d.text((x,y),t,font=ImageFont.truetype(__import__('os').environ.get('MARS_CJK_FONT','DejaVuSans.ttf'),size),fill=c)
label(38,15,'连续沙尘体   /   七阶段形态复核',30)
label(820,23,'参考录屏',22,'#f5be62')
label(1000,23,sys.argv[1],22,'#61dcd6')
for j,(k,title) in enumerate([('area','地表纹理显著衰减比例'),('ridge','远山反差保留率'),('rock','近石反差保留率'),('width','最大连通区域水平跨度')]):
    y=112+j*216
    label(44,y-31,title,19)
    for n,lo in enumerate([0,51,71,87,103,108,146]):
        x=91+int(1100*lo/162)
        end=[51,71,87,103,108,146,162][n]
        d.rectangle((x,y,91+int(1100*end/162),y+172),fill=['#202e3b','#293a46'][n%2])
        label(x+6,y+2,str(n+1),14)
    for perc in (0,50,100):
        h=y+170-perc*1.28
        d.line((91,h,1191,h),fill='#405362')
        label(23,h-13,f'{perc}%',15)
    for a,c in [(r,'#f5be62'),(s,'#61dcd6')]:
        d.line([(91+i*1100/(len(a)-1),y+170-val*128) for i,val in enumerate(a[k])],fill=c,width=3)
label(45,949,'横轴按整段进程对齐，分区为参考片的七个阶段。地形与镜头不同，纹理衰减仅用于视觉对照。',17)
img.save(base/'curves.png')
d=load(base/'gust_front/dynamics_samples.csv')
e=np.load(base/'gust_front/events.npz')
print(len(d),len(e['t']),d['t_us'][-1],np.min(np.diff(e['t'])))
for j in (1,2,3,4,5,6,7):
    u=s[r['phase'][np.rint(np.linspace(0,162,211)).astype(int)]==j]
    print(j,'medians',np.round([np.median(u[k]) for k in ['area','ridge','rock','width']],3))
