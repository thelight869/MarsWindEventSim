from report87 import folder,frame,np,Image,ImageDraw,ff,Path,check
from PIL import ImageFont
out=Path("outputs/volume88")
fonts=[ImageFont.truetype(__import__('os').environ.get('MARS_CJK_FONT','DejaVuSans.ttf'),k) for k in (16,19,22)]
def save(name,count,rate,size,draw):
    path=out/name
    wr=ff.write_frames(str(path),size,fps=rate,codec='libx264',quality=8,macro_block_size=1)
    wr.send(None)
    for i in range(count):
        pic=draw(i)
        wr.send(pic.tobytes())
        if name=='gust.mp4' and i in (60,105,135,210,240):pic.resize((800,355)).save(out/f'gust{i}.jpg',quality=95)
    wr.close()
    r=ff.read_frames(str(path));next(r)
    assert sum(1 for _ in r)==count
    print(name,count,flush=True)
def run():
    a=np.genfromtxt(folder(88)/'dynamics_samples.csv',names=True,delimiter=',')
    assert len(a)==301
    local=np.diff(a['bed_emitted'],prepend=0)*30
    external=np.diff(a['upstream'],prepend=0)*30
    assert min(local.min(),external.min())>-1e-5
    np.savetxt(out/'response.csv',np.c_[a['t_us'],a['wind_mean'],a['wind_peak'],a['above_threshold'],local,external,a['airborne'],a['entrained']],delimiter=',',header='t_us,wind_mean,wind_peak,above_threshold,bed_optical_rate,upstream_optical_rate,airborne,entrained',comments='')
    def panel(i,events=False):
        img=Image.new('RGB',(1280,568),'#11191f')
        draw=ImageDraw.Draw(img)
        def text(x,y,s,col='#e8eff2',idx=1):draw.text((x,y),s,font=fonts[idx],fill=col)
        p=frame(88,i)
        if events:img.paste(p.crop((0,31,1280,391)),(0,48))
        else:
            img.paste(frame(87,i).crop((0,31,640,391)),(0,48))
            img.paste(p.crop((0,31,640,391)),(640,48))
        text(20,9,'V8.8   /   RGB' if events else 'V8.7   /   原有来尘')
        text(660,9,'EVIS   /   阈值 0.24' if events else 'V8.8   /   阵风起砂','#ffcc89')
        text(1172,9,f'{i/30:05.2f} s')
        text(18,419,f"V8.8     近地峰值风速   {a['wind_peak'][i]:.1f} m/s     |     超过起砂阈值的面积   {100*a['above_threshold'][i]:.1f}%     |     空中代表粒子   {a['airborne'][i]:.0f}")
        for j,(y,label,col) in enumerate([(a['above_threshold'],'超阈面积占比','#70d0db'),(local,'地表起砂速率（相对值）','#ffc680')]):
            left=20+640*j
            text(left,456,label,col,0)
            draw.line((left,542,left+600,542),fill='#41515c')
            pts=[(left+2*k,541-round(56*t/max(y.max(),1e-10))) for k,t in enumerate(y)]
            draw.line(pts,fill='#465967',width=2)
            if i:draw.line(pts[:i+1],fill=col,width=3)
            x,z=pts[i]
            draw.ellipse((x-4,z-4,x+4,z+4),fill=col)
            text(left,544,'0 s',idx=0);text(left+562,544,'10 s',idx=0)
        return img
    save('gust.mp4',301,30,(1280,568),panel)
    save('events.mp4',301,30,(1280,568),lambda i:panel(i,True))
    save('rgb.mp4',301,30,(640,360),lambda i:frame(88,i).crop((0,31,640,391)))
    for name,y in [('local',local),('upstream',external),('v',a['wind_peak']),('air',a['airborne']),('above',a['above_threshold'])]:
        print(name, y.max(),y.argmax()/30,y[-1])
    print('total',a['bed_emitted'][-1],a['upstream'][-1],a['entrained'].sum(),a['volume_mass'][-1])
if __name__=='__main__':run()
