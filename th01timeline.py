from th01common import *
# Each x column aggregates 10 nonoverlapping 2ms windows. Counts taken from timestamps.
im=Image.new('RGB',(1770,1020),'#101a24');g=ImageDraw.Draw(im)
draw(g,(28,41),'事件在什么时候出现？',30,'white',True)
draw(g,(1740,41),'每格 20 ms   /   纵轴为阈值   /   原始正负事件总数',18,'#b6cfdc',False,'rm')
cfg=[('near','近景地面'),('rock','岩石表面'),('ring','岩石外侧 15 像素'),('central','中央偏上浓尘区')]
values=[]
for c in codes:
 e,t=get(c)
 values.append([np.bincount((t[regions[r][e['y'],e['x']]]-1)//20000,minlength=500) for r,_ in cfg])
v=np.array(values);np.save(root/'timeline.npy',v)
color=np.array([[31,47,60],[34,85,120],[30,142,160],[92,203,169],[237,209,109],[248,141,79],[245,83,76],[255,224,218]],'u1')
bins=[1,5,20,100,500,2000,10000]
for k,(r,label) in enumerate(cfg):
 y0=105+k*212
 draw(g,(28,y0),label,21,'white',True)
 for i,c in enumerate(codes):
    yy=y0+22+30*i
    draw(g,(108,yy+13),f'±{c/100:.2f}',17,'#d6dfed',True,'rm')
    im.paste(Image.fromarray(color[np.digitize(v[i,k],bins)][None]).resize((1500,26),Image.Resampling.NEAREST),(130,yy))
    draw(g,(1742,yy+13),f'{v[i,k].sum():,}',16,'#d6dfed',False,'rm')
 for s in range(11):
    u=130+150*s
    draw(g,(u,y0),str(s)+' s',15,'#c5d6df',False,'mm')
    g.line((u,y0+18,u,y0+169),fill='#536172')
 g.rectangle((1150,y0+19,1225,y0+170),outline='#ffffff',width=2)
draw(g,(28,969),'事件数',17)
for i,lab in enumerate(['0','1–4','5–19','20–99','100–499','500–1999','2000–9999','≥10000']):
 u=130+145*i;g.rectangle((u,960,u+22,978),fill=tuple(map(int,color[i])));draw(g,(u+30,969),lab,16)
draw(g,(1740,969),'白框 6.8–7.3 s    /    右侧为全程总数',17,'#cadbe4',False,'rm')
im.save(out/'TH-timeline.png')
