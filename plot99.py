from view99 import *
from diagnostics99 import read,score
im=Image.new('RGB',(1380,1030),'#101922');d=ImageDraw.Draw(im)
draw(d,(60,50),'两波阵风之间，尘留在哪里？',35,'white',True)
for j,n in enumerate(names):
 draw(d,(65+j*407,106),n,23,colors[j],True)
obs=read(root/'observer-PS.csv')
for row,(col,title) in enumerate([('center','画面中央上部遮蔽率  /  %'),('mid3m','中央上层消光库存  /  m²     ·     |x| < 10 m，z > 3 m'),('far3m','远场上层消光库存  /  m²     ·     y > 20 m，z > 3 m')]):
 y=180+row*275
 draw(d,(65,y-22),title,21)
 data=[]
 for k in tags:
    if not row:v=read(score/'F98high01/frames.csv')[col] if k=='old' else obs[obs['tag']==k][col]
    else:v=read(root/('cuts-'+k)/'mass.csv')[col]
    data.append(v*100 if not row else v)
 m=100 if not row else int(np.ceil(np.max(data)/100)*100)
 d.rectangle((590,y+6,830,y+206),'#293847')
 for i in range(11):
    x=110+i*120
    d.line((x,y+6,x,y+206),'#334352')
    draw(d,(x,y+225),str(i)+' s',16,anchor='mm')
 for i in range(5):
    h=y+206-50*i
    d.line((110,h,1310,h),'#40505f')
    draw(d,(94,h),str(int(m*i/4)),17,anchor='rm')
 for c,a in zip(colors,data):d.line([(110+i*4,y+206-200*float(v)/m) for i,v in enumerate(a)],c,3)
draw(d,(66,995),'阴影为 4–6 秒，共 61 个采样点。下两图直接积分三维消光场，独立于相机。',20)
im.save(out/'V99-profile.png')
