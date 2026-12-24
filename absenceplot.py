from view99 import draw,Image,ImageDraw,out
from pathlib import Path
import numpy as np,cv2 as cv
root=Path('outputs/absence01')
im=Image.new('RGB',(1380,1030),'#0d1722');g=ImageDraw.Draw(im)
draw(g,(38,41),'同一视角，事件减少在哪里？',33,'white',True)
draw(g,(38,92),'按每个像素收到的原始事件计数，正负合并。每行两幅使用相同色标。',21)
for col,tag in enumerate(['V10','MVP']):
 x=36+col*667
 draw(g,(x,141),['原场景  /  V10','新场景  /  MVP 01'][col],23,'#ffcb8e',True)
 for j,(q,cap) in enumerate([('all',18),('dense',2)]):
    y=170+j*428
    a=np.load(root/(tag+q+'.npz'))['events']
    color=cv.applyColorMap(np.uint8(np.clip(a/cap,0,1)*255),cv.COLORMAP_INFERNO)[:,:,::-1]
    im.paste(Image.fromarray(color),(x,y))
    if not j:
        g.rectangle((x,y+240,x+639,y+359),outline='#60ebde',width=2)
        label=f'10 秒全程   ·   青框内 {a[240:].sum():,} 个事件    /    黑 0，亮黄 ≥18'
    else:
        g.rectangle((x+256,y+25,x+383,y+104),outline='#60ebde',width=2)
        label=f'6.8–7.3 秒   ·   青框内 {a[25:105,256:384].sum():,} 个事件    /    黑 0，亮黄 ≥2'
    draw(g,(x,y+387),label,19)
im.save(out/'MVP-event-map.png')
