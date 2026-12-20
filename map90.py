from regional90 import *
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg as ff
font=ImageFont.truetype(__import__('os').environ.get('MARS_CJK_FONT','DejaVuSans.ttf'),18)
large=ImageFont.truetype(__import__('os').environ.get('MARS_CJK_FONT','DejaVuSans.ttf'),24)
def draw(i,a):
    img=Image.new('RGB',(1120,724),'#101821')
    # World raster at 13 pixels per metre. Fixed tone curve for every instant.
    stops=[0,.05,.2,.5,1.,2.,4.,8.]
    colors=np.array([[23,36,48],[30,56,70],[46,94,107],[77,137,132],[186,165,109],[229,138,73],[242,173,103],[255,234,187]])
    q=np.stack([np.interp(a.T[::-1],stops,ch) for ch in colors.T],axis=2)
    img.paste(Image.fromarray(q.astype('uint8')).resize((1040,520),Image.Resampling.BILINEAR),(40,88))
    d=ImageDraw.Draw(img)
    def xy(x,y):return (round(560+13*x),round(478-13*y))
    def label(x,y,s,col='#f6f1e7',f=font):d.text((x,y),s,font=f,fill=col)
    label(40,12,'区域输运测试   /   俯视图     80 m × 40 m',f=large)
    label(945,12,f'{i/10:04.1f} s',f=large)
    label(40,51,'主风向   ←     从右向左         白线为水平视场边界，虚线为旧计算域')
    for x in range(-40,41,10):
        u,v=xy(x,-10)
        label(u-14,v+4,str(x))
    for y in [-10,0,10,20,30]:
        u,v=xy(-40,y)
        label(6,v-10,str(y))
    for x in [-10,19.5]:
        for y in np.arange(-5.5,13,.9):d.line([xy(x,y),xy(x,y+.45)],fill='#efcb99',width=2)
    for y in [-5.5,13]:
        for x in np.arange(-10,19.5,.9):d.line([xy(x,y),xy(x+.45,y)],fill='#efcb99',width=2)
    for s in [-1,1]:d.line([xy(0,-5.3),xy(s*35.3*np.tan(np.deg2rad(44)),30)],fill='#f0f6ff',width=2)
    u,v=xy(0,-5.3)
    d.ellipse((u-6,v-6,u+6,v+6),fill='white')
    label(u+14,v+8,'相机')
    for x in [-30,-20,-10,0,10,20,32]:
        u,v=xy(x,19)
        d.ellipse((u-4,v-4,u+4,v+4),fill='#fff4d7',outline='black')
    label(40,651,'垂直光学厚度',f=font)
    for j,z in enumerate(stops):
        u=212+j*104
        d.rectangle((u,650,u+94,665),fill=tuple(colors[j]))
        label(u,671,str(z))
    return img
if __name__=='__main__':
    a=np.load(out/'columns.npy')
    assert a.shape==(101,160,80)
    p=out/'transport.mp4'
    w=ff.write_frames(str(p),(1120,724),fps=10,codec='libx264',quality=8,macro_block_size=1)
    w.send(None)
    for i,row in enumerate(a):
        img=draw(i,row)
        if i in [45,72,90]:img.save(out/f'view{i}.png')
        w.send(img.tobytes())
    w.close()
    r=ff.read_frames(str(p));next(r);assert sum(1 for _ in r)==101
    b=np.genfromtxt(out/'regional.csv',delimiter=',',names=True)
    print('peak area',b['footprint'].max(),'closure',b['balance_error'].max())
    for key in b.dtype.names[5:]:
        hits=np.flatnonzero(b[key]>.1)
        print(key,hits[0]/10 if hits.size else None,b[key].max())
    print('west inventory',b['west_inventory'].max())
