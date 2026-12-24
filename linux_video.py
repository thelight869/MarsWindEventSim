import sys,subprocess,csv
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np
from src.events import event_image
import benchmark_dust as bench
source=Path('report97.py').read_text()
exec(source[:source.index('def encode')])
out=Path('../../outputs')
fonts=[ImageFont.truetype('DejaVuSans.ttf',i) for i in (15,17,19)]
def encode(tags,name):
 h=432*len(tags)
 p=out/(name+'.mp4')
 proc=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s',f'1280x{h}','-r','30','-i','-','-c:v','libx264','-threads','4','-preset','veryfast','-crf','13','-pix_fmt','yuv420p','-movflags','+faststart',str(p)],stdin=subprocess.PIPE)
 tables={t:read(folder(t)/'replay.csv')['events'] for t in tags}
 for i in range(1,301):
    canvas=Image.new('RGB',(1280,h),'#101820')
    draw=ImageDraw.Draw(canvas)
    for j,t in enumerate(tags):
        y=j*432
        with Image.open(folder(t)/'preview_frames'/f'{i:06d}.png') as im:canvas.paste(im.crop((0,31,1280,391)),(0,y+40))
        title='V9.2r   /   archived FP16 optical depth' if t=='L92r' else 'V9.7 Reference   /   0.5 m exact ray lengths'
        draw.text((14,y+8),title,font=fonts[2],fill='#ffcd92')
        draw.text((475,y+9),f'RGB   {i/30:6.3f} s',font=fonts[1],fill='white')
        draw.text((656,y+9),'EVIS     30 Hz HDR input    /    33.33 ms',font=fonts[1],fill='#a2e7ff')
        draw.text((1030,y+9),f'{int(tables[t][i]):6,d} events',font=fonts[1],fill='white')
        draw.text((14,y+405),'Offline replay    /    1x    /    RGB 30 Hz    /    no frame interpolation',font=fonts[0],fill='#d3dae1')
        draw.text((656,y+405),'6.8 m/s    180°    seed 42    threshold ±0.24',font=fonts[0],fill='#d3dae1')
        draw.text((1070,y+405),'ON +',font=fonts[0],fill='#ff6868')
        draw.text((1140,y+405),'OFF −',font=fonts[0],fill='#64cfff')
    proc.stdin.write(canvas.tobytes())
 proc.stdin.close();assert proc.wait()==0
 reader=ff.read_frames(str(p));meta=next(reader)
 assert sum(1 for _ in reader)==300 and meta['fps']==30
 print(p,meta['size'],flush=True)
if __name__=='__main__':
 t=sys.argv[1]
 if t=='both':
    encode(['L92r','L97ref'],'Mars-comparison')
    sys.exit()
 q=stream(t)
 b=q[(q[:,2]>=500)&(q[:,2]<1500)]
 print(t,q[:,1].sum(),len(b),*np.nanmedian(b[:,3:],0),flush=True)
 np.savetxt(folder(t)/'windows.csv',q,delimiter=',',header='frame,events,active,isolated,largest',comments='')
 encode([t],{'L92r':'Mars-V92r','L97ref':'Mars-V97ref'}[t])
 bench.score(t)
