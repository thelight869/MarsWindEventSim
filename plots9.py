from density9 import *
from PIL import ImageFont
def text(im,x,y,s,size=18,col='#f5f5f5'):
 ImageDraw.Draw(im).text((x,y),s,font=ImageFont.truetype(__import__('os').environ.get('MARS_CJK_FONT','DejaVuSans.ttf'),size),fill=col)
def render(name):
 im=Image.new('RGB',(1200,875),'#121b25')
 rows=list(csv.DictReader(open(out/(name+'-depth.csv'))))
 old=list(csv.DictReader(open(out/'volume83-depth.csv')))
 text(im,30,18,'沙尘透射率  /  分层时间曲线',27)
 text(im,760,23,'V8.3',21,'#edac70')
 text(im,930,23,name,21,'#53dfce')
 for j,(k,title) in enumerate(zip(['near','mid','far','rock'],['近景  < 5.37 m','中景  5.37–12.41 m','远景  > 12.41 m','岩石及投影区域'])):
  y=100+j*190
  text(im,35,y-27,title)
  for m,(l,h) in enumerate(zip([0,51,71,87,103,108,146],[51,71,87,103,108,146,162])):
   x=80+int(l/162*1070)
   ImageDraw.Draw(im).rectangle((x,y,80+int(h/162*1070),y+145),fill=['#223444','#1c2936'][m%2])
   text(im,x+3,y,str(m+1),13)
  for n in (0,50,100):
   text(im,18,y+133-1.23*n,str(n)+'%',14)
  for r,col in [(old,'#edac70'),(rows,'#53dfce')]:
   a=[float(i['T50']) for i in r if i['zone']==k]
   ImageDraw.Draw(im).line([(80+n*1070/210,y+143-123*v) for n,v in enumerate(a)],fill=col,width=3)
 text(im,26,843,'每帧取区域像素透射率中位数，越低表示遮挡越强。横轴为 0–7 秒，分区沿用参考片七阶段。',16)
 im.save(out/(name+'-transmission.png'))
def slices(name):
 d=Path('outputs')/name/'gust_front/volume'
 im=Image.new('RGB',(1100,818),'#121b25')
 text(im,20,10,'三维消光场水平切片   /   向左来流',25)
 for i,n in enumerate([90,135,165,210]):
  data=np.load(d/f'{n:06d}.npz')
  c=data['extinction']
  text(im,130+245*i,55,f'{n/30:g} s')
  for j,z in enumerate([3.125,1.375,.375]):
   k=int((z-data['lower'][2])/data['cell'])
   a=c[:,::-1,k].T
   heat=cv.applyColorMap(np.clip(a*255,0,255).astype('uint8'),cv.COLORMAP_INFERNO)
   im.paste(Image.fromarray(heat[:,:,::-1]).resize((235,217)),(110+i*245,90+j*227))
   text(im,8,180+j*227,str(z)+' m',17)
 text(im,20,780,'高度相对场景原点。黑色至亮黄对应消光系数 0–1 m⁻¹，超过 1 截色。',16)
 im.save(out/(name+'-slices.png'))
if __name__=='__main__':
 slices(sys.argv[1]);render(sys.argv[1])
