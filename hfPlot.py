from hfView import *
im=Image.new('RGB',(1540,1060),'#0c1720');dr=ImageDraw.Draw(im)
def txt(x,y,s,n=21,c='#d9e7f0',a='lm'):draw(dr,(x,y),s,n,c,False,a)
txt(55,51,'第 7 秒  /  遮蔽率与亮度变化',35,'white')
txt(55,102,'上两图取原版中央上部区域（128 × 80 像素）     ·     每 33.33 ms 统计一次',23)
z=np.genfromtxt(d/'archive.csv',names=True,delimiter=',')
z=z[164:255]
for j,(col,name,c) in enumerate([('center','遮蔽率  /  %','#ffca76'),('centerEvents','IEBCS 事件数','#87cdfd')]):
 y=175+j*235
 v=z[col]*(100 if not j else 1);m=100 if not j else int(np.ceil(v.max()/500)*500)
 txt(55,y-31,name,21,c)
 for i in range(7):
    x=155+i*215
    dr.line((x,y,x,y+165),'#283e50' if i!=3 else '#db9a70',2)
    txt(x,y+186,str(5.5+i/2)+' s',18,a='mm')
 for i in range(3):
    yy=y+165-82.5*i
    dr.line((155,yy,1445,yy),'#354859')
    txt(138,yy,str(int(m*i/2)),18,a='rm')
 dr.line([(155+i*1290/90,y+165-165*t/m) for i,t in enumerate(v)],c,4)
 txt(817,y+29 if j==0 else y+127,'99.85%' if not j else '0 事件',23,c)
txt(55,646,'全画面事件时间分布    /    6.966667–7.000000 秒',27,'white')
txt(55,686,'每格约 0.167 ms，各行按自身最高值归一化。右侧为该窗口事件总数。',20)
for i,r in enumerate(rates):
 x,y,t,p=get(r);t=t[(t>6966667)&(t<=7000000)]
 h=np.histogram(t,bins=200,range=(6966667,7000000))[0]
 Y=790+i*77;c=colors[i];txt(137,Y-29,f'{r} Hz',21,c,'rm')
 dr.line((155,Y,1355,Y),'#42566c')
 for k,n in enumerate(h):
    if n:dr.rectangle((155+6*k,Y-1-58*n/h.max(),159+6*k,Y-1),c)
 txt(1390,Y-27,f'{len(t):,}',24,c)
im.save(out/'HF-diagnosis.png')
