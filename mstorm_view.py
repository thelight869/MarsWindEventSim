from mstorm_common import *
from view99 import draw,Image,ImageDraw,subprocess
def encoder(name,W,H):
 return subprocess.Popen(['ffmpeg','-loglevel','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','120','-i','-','-c:v','libx264','-threads','4','-crf','14','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(out/f'MVP-Storm-{name}.mp4')],stdin=subprocess.PIPE)
def close(p):p.stdin.close();assert p.wait()==0
def canvas(w,h,labels,subtitle):
 im=Image.new('RGB',(w*640,h*400+40),'#0c1720');g=ImageDraw.Draw(im)
 for n,(title,col) in enumerate(labels):draw(g,(640*(n%w)+12,400*(n//w)+20),title,19,col,True)
 draw(g,(15,h*400+20),subtitle,17)
 return np.asarray(im).copy()
def text(im,x,y,s):
 cv.putText(im,s,(x,y),cv.FONT_HERSHEY_DUPLEX,.58,(230,237,243),1,cv.LINE_AA)
def insert(im,n,pic,count=None):
 w=im.shape[1]//640;x=(n%w)*640;y=(n//w)*400
 im[y+40:y+400,x:x+640]=pic
 if count is not None:text(im,x+478,y+27,f'{count:7,} ev')
def fade(e,t,ts):
 l,h=t.searchsorted([ts-45000,ts],side='right')
 z=e[l:h];k=z['y'].astype(int)*640+z['x']
 last=np.full(640*360,-1,'i')
 np.maximum.at(last,k,np.arange(len(k),dtype='i'))
 ids=np.flatnonzero(last>=0);idx=last[ids]
 intensity=np.exp((z['t'][idx]-ts)/5000.)
 c=np.where((z['p'][idx]>0)[:,None],[255,16,16],[16,180,255])
 pic=np.full((360*640,3),16,'uint8')
 pic[ids]=np.rint(16+(c-16)*intensity[:,None])
 return pic.reshape(360,640,3)
def one(r):
 e,t=stream(r)
 header=[(f'MVP 01   /   风场 {r} Hz    ·    RGB','white'),('IEBCS     /     8.33 ms    全事件','#8be3f0'),('IEBCS     /     2 ms    最近窗口','#ffcb89'),('时间衰减图     /     最近极性    τ = 5 ms','#a9ecbd')]
 footer='120 FPS    ·    原速    ·    0.125 m    ·    输运与光学 1920 Hz    ·    无插帧    ·    阈值 ±0.24    ·    ON 红    OFF 青'
 template=canvas(2,2,header,footer)
 dual=canvas(2,1,header[:2],footer)
 p=encoder(str(r),1280,440);q=encoder(str(r)+'-views',1280,840)
 lo=0
 for i,ts in enumerate(frames,1):
    im=template.copy()
    a,h=t.searchsorted([ts-2000,ts],side='right')
    rgbpath=folder(r)/'rgb120'/f'{i}.png';waitfile(rgbpath)
    insert(im,0,cv.imread(str(rgbpath))[:,:,::-1])
    text(im,449,27,f'{ts/1e6:8.5f} s')
    insert(im,1,event_image(e[lo:h],(360,640)),h-lo)
    insert(im,2,event_image(e[a:h],(360,640)),h-a)
    insert(im,3,fade(e,t,ts))
    dual[:400]=im[:400];p.stdin.write(dual.tobytes());q.stdin.write(im.tobytes())
    if i in [360,840]:Image.fromarray(im).save(base/f'views{r}-{i}.png')
    lo=h
 close(p);close(q);assert lo==len(e)
 print(r,lo,flush=True)
if __name__=='__main__':one(240)
