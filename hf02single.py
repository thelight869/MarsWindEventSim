from hf02view import *
def single():
 e=get(1920);tt=e['t'].copy()
 template=Image.new('RGB',(1280,432),'#0c1720');g=ImageDraw.Draw(template)
 draw(g,(16,20),'RGB    /    V9.9 S     ·     120 FPS     ·     原速',21,'white',True)
 draw(g,(655,20),'IEBCS     /     1920 Hz     ·     1 ms',21,colors[2],True)
 draw(g,(16,415),'网格 0.125 m     ·     6.8 m/s     ·     逐步投影     ·     无插帧',16)
 draw(g,(655,415),'阈值 ±0.24     ·     ON 红   OFF 青     ·     每 8.33 ms 取最近 1 ms',16)
 p=subprocess.Popen(['ffmpeg','-loglevel','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','1280x432','-r','120','-i','-','-c:v','libx264','-threads','3','-crf','13','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'HF2-1920Hz.mp4')],stdin=subprocess.PIPE)
 for t in times(False):
    im=template.copy();dr=ImageDraw.Draw(im)
    with Image.open(d/'rgb'/f'{round(t*1920/1e6)}.png') as pic:im.paste(pic,(0,40))
    l,h=tt.searchsorted([t-1000,t],side='right')
    im.paste(Image.fromarray(event_image(e[l:h],(360,640))),(640,40))
    draw(dr,(468,20),f'{t/1e6:8.5f} s',20)
    draw(dr,(1090,20),f'{h-l:6,} 事件',20)
    p.stdin.write(im.tobytes())
 p.stdin.close();assert p.wait()==0
if __name__=='__main__':single()
