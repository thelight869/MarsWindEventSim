from view99 import *
d=np.genfromtxt(out/'Grain01-timeline.csv',delimiter=',',names=True)
im=Image.new('RGB',(1480,854),'#0d1923');g=ImageDraw.Draw(im)
draw(g,(64,51),'Grain01     /     起沙、两波阵风与恢复',32,'white',True)
draw(g,(1410,51),'20 秒   ·   世界坐标动力学   ·   30 Hz 统计',20,'#a9bbcb',False,'rm')
for j,(arr,lim,label,color) in enumerate([(d['velocity_rms'],10,'场速 RMS（m/s，含沉降项）','#61dacc'),(d['airborne']/1e4,13,'在飞沙粒（万）','#ffbd6c'),(100*d['mean_dust_transmission'],100,'连续尘场平均透射率（%）','#82b7ff')]):
 top=144+j*222
 draw(g,(60,top-27),label,21,color,True)
 g.rectangle((758,top,1408,top+152),fill='#132735')
 for i in range(11):
    x=108+130*i
    g.line((x,top,x,top+152),fill='#344451')
    if j==2:draw(g,(x,top+175),str(2*i),18,'#c6d1dc',False,'mm')
 for v in [0,.5,1]:
    y=top+152*(1-v)
    g.line((108,y,1408,y),fill='#344451')
    draw(g,(94,y),f'{lim*v:g}',17,'#b6cada',False,'rm')
 g.line([(108+t*65,top+152*(1-v/lim)) for t,v in zip(d['s'],arr)],fill=color,width=4)
 draw(g,(1408,top-27),['10 s 起逐渐减风','累计起跳 454,856 粒','开场 99.61%    最低 8.14%    结尾 99.53%'][j],19,'#dce6ee',False,'rm')
draw(g,(1410,824),'模拟时间（秒）',17,'#b6cada',False,'rm')
im.save(out/'Grain01-timeline.png')
