from view99 import *
data=Path('outputs/far01')
s=np.load('outputs/mvpstorm/ground.npz')
h=s['solid'];z=-2+(np.arange(96)+.5)*.125
can=(h-s['floor']<1e-4)&(z[(z[None,None,:]>h[:,:,None]).argmax(2)]-s['floor']<=.125001)
x,y=np.mgrid[:640,:320];y=(y+.5)/8-10
k=np.clip((y-14.75)/2,0,1);k=k*k*(3-2*k)*can
assert (k>0).sum()==76874 and (k[y<14.75]==0).all()
im=Image.new('RGB',(1360,868),'#0c1721');g=ImageDraw.Draw(im)
draw(g,(40,49),'Far01     /     起沙区位置',32,'white',True)
draw(g,(1318,49),'俯视图   ·   80 × 40 m    /    风向从右到左',21,'#afd5de',False,'rm')
a=np.uint8(np.array([36,57,70])+(np.array([210,134,67])-np.array([36,57,70]))*k[...,None])
a[~can]=[95,104,111]
im.paste(Image.fromarray(a.transpose(1,0,2)[::-1]).resize((1280,640),0),(40,103))
X=lambda v:680+v*16
Y=lambda v:583-v*16
for v in (-30,-20,-10,0,10,20,30):
 draw(g,(X(v),765),str(v)+' m',16,'#adc1cd',False,'mm')
for sign in (-1,1):
 g.line((680,Y(-5.3),X(sign*35.3*np.tan(np.deg2rad(44))),Y(30)),fill='#a5d7e2',width=2)
g.line((40,Y(14.75),1320,Y(14.75)),fill='#ffda94',width=3)
draw(g,(66,170),'供沙区',26,'#101925',True)
draw(g,(66,225),'距镜头前方 20.05 – 35.30 m',20,'#101925')
draw(g,(66,418),'关闭本地起沙',24,'#d1e5ec',True)
draw(g,(66,460),'保留风与沙粒输运',19,'#b9cfdb')
g.line((680,Y(-5.3),680,Y(14.75)),fill='#74efd4',width=3)
g.line((670,Y(14.75),690,Y(14.75)),fill='#74efd4',width=4)
draw(g,(700,505),'20.05 m',23,'#74efd4',True)
g.ellipse((671,Y(-5.3)-9,689,Y(-5.3)+9),fill='white')
draw(g,(680,702),'相机',18,'white',True,'mm')
draw(g,(41,824),'浅蓝线为水平视场边界。橙色表示可供沙地面，灰色为固体等不可供沙位置。',20,'#c4d2db')
im.save(out/'Far01-map.png')
im.resize((680,434)).save(data/'map.png')
