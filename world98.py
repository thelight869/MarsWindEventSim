"""Two perpendicular cuts of the same extinction volume. No camera input."""
from base98 import *
from PIL import Image,ImageDraw,ImageFont
import cv2 as cv,subprocess,imageio_ffmpeg as ff
cv.setNumThreads(1)
out=Path('../../outputs/Full98-sections.mp4')
d=root/'high01'
fnt=lambda n:ImageFont.truetype('DejaVuSans.ttf',n)
big,mid,small=fnt(23),fnt(17),fnt(15)
def heat(grid):
 return Image.fromarray(cv.applyColorMap(np.rint(255*np.clip(grid/.8,0,1)).astype('uint8'),cv.COLORMAP_INFERNO)[:,:,::-1])
def frame(i):
    p=d/f'{i:03d}.npy'
    for _ in range(2400):
        if p.exists():break
        time.sleep(.5)
    a=np.load(p,mmap_mode='r')
    return a[:,:,27].T[::-1].copy(),a[:,122,:].T[::-1].copy()
def motion(old,new):
    # 4 m blocks, 0.1 s lag, 3 m search, x right, y down in array coordinates.
    data=[]
    for y in range(32,257,32):
        for x in range(32,577,32):
            patch=old[y:y+32,x:x+32]
            if patch.mean()<.025 or patch.std()<.005:continue
            r=cv.matchTemplate(new[y-24:y+56,x-24:x+56],patch,cv.TM_CCOEFF_NORMED)
            _,peak,_,(u,v)=cv.minMaxLoc(r)
            if peak<.8 or min(u,v,48-u,48-v)==0 or (u==24 and v==24):continue
            data.append([x,y,u-24,24-v,peak])
    return data
def run():
    p=subprocess.Popen(['ffmpeg','-loglevel','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','1280x944','-r','30','-i','-','-c:v','libx264','-threads','2','-crf','15','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],stdin=subprocess.PIPE)
    f=(d/'motion.csv').open('x');w=csv.writer(f);w.writerow('frame,x_px,y_px,dx_px,dy_world_px,correlation'.split(','))
    old=frame(0)[0]
    for i in range(1,301):
        top,side=frame(i)
        if i%3==0:
            for r in motion(old,top):w.writerow([i,*r])
            f.flush();old=top
        image=Image.new('RGB',(1280,944),'#101820')
        dr=ImageDraw.Draw(image)
        dr.text((24,12),'V9.8    /    World-space extinction     ·     0.125 m grid',font=big,fill='#fee0ae')
        dr.text((940,15),f'30 Hz    /    1x    /    {i/30:6.3f} s',font=mid,fill='white')
        dr.text((80,56),'PLAN    z = 1.4375 m',font=mid,fill='white')
        dr.text((830,56),'←    Nominal wind   6.8 m/s    ·    180°',font=mid,fill='#ade9fb')
        for grid,yy,hh,labels in [(top,85,560,[30,20,10,0,-10]),(side,716,168,[10,4,-2])]:
            image.paste(heat(grid).resize((1120,hh),Image.Resampling.NEAREST),(80,yy))
            for j,val in enumerate(labels):
                dr.text((69,yy+hh*j/(len(labels)-1)),str(val),anchor='rm',font=small,fill='#b7cad6')
        dr.text((22,365),'y',font=mid,fill='#c5d9de')
        dr.text((22,800),'z',font=mid,fill='#c5d9de')
        for x in range(80,1200,16):dr.line((x,645-14*15.3125,x+7,645-14*15.3125),fill='#8bd2e8')
        dr.text((80,673),'SECTION    y = 5.3125 m    /    dashed line above',font=mid,fill='#ade9fb')
        image.paste(heat(np.linspace(0,.8,240,dtype='f')[None,:]).resize((240,15)),(883,677))
        dr.text((659,673),'Extinction   (1/m)      0',font=mid,fill='white');dr.text((1134,673),'≥0.8',font=mid,fill='white')
        for x in range(-40,41,10):dr.text((640+14*x,901),str(x),anchor='mm',font=small,fill='#bdcdda')
        dr.text((640,926),'World x (m)    /    offline, no interpolation    /    seed 42',anchor='mm',font=small,fill='#bdcdda')
        p.stdin.write(image.tobytes())
    f.close();p.stdin.close();assert p.wait()==0
    r=ff.read_frames(str(out));print(next(r));assert sum(1 for _ in r)==300
if __name__=='__main__':run()
