from report87 import *
from PIL import ImageFont
dest=Path('outputs/volume89')
def read(p):
    return np.genfromtxt(p,delimiter=',',names=True)
def series(k):
    a=read(out/f'frame{k}.csv')
    d=read(folder(k)/'dynamics_samples.csv')
    assert len(d)==301 and np.allclose(a['frame']/30,d['t_us']/1e6,atol=1.e-6)
    return np.stack([a['area'],d['sky_mean_opacity']])
def summarize(data):
    with open(dest/'continuity.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow('version max_rise_area max_drop_area max_rise_sky max_drop_sky area_5_5 sky_5_5 gap_frames_4_to_7 min_area_4_to_7 min_sky_4_to_7'.split())
        for k,a in data.items():
            gap=a[:,120:211]
            row=[k]
            for z in a:
                delta=z[15:]-z[:-15]
                row.extend([delta.max(),-delta.min()])
            row.extend([*a[:,165],np.all(gap<.05,0).sum(),*gap.min(1)])
            print('continuity',np.round(row,4));w.writerow(row)
    d=read(folder(89)/'dynamics_samples.csv')
    print('bed/upstream',d['bed_emitted'][-1],d['upstream'][-1])
    print('ground increments',np.diff(d['bed_emitted'][::30]).round(2))
    print('sky',data[89][1,::15].round(2),'area',data[89][0,::15].round(2))
    print('air',d['airborne'].max(),'wind',d['wind_peak'].max())
    return d
def videos(data,d):
    font=ImageFont.truetype(__import__('os').environ.get('MARS_CJK_FONT','DejaVuSans.ttf'),18)
    def stream(name,size):
        w=ff.write_frames(str(dest/name),size,fps=30,codec='libx264',quality=8,macro_block_size=1)
        w.send(None)
        return w
    streams=[stream(n,s) for n,s in [('compare.mp4',(1280,560)),('events.mp4',(1280,400)),('rgb.mp4',(640,360))]]
    base=Image.new('RGB',(1280,560),'#11191f')
    pen=ImageDraw.Draw(base)
    for j,title in enumerate(['地表纹理衰减面积','天空平均不透明度']):
        x=20+j*640
        pen.text((x,410),title,fill='#e5edf2',font=font)
        for y in [448,489,530]:pen.line((x,y,x+600,y),fill='#34414b')
        for k,col,dx in [(87,'#9fb9da',310),(88,'#bc9096',405),(89,'#ffba6a',500)]:
            pen.text((x+dx,410),f'V8.{k%10}',fill=col,font=font)
            pen.line([(x+2*i,530-int(v*82)) for i,v in enumerate(data[k][j])],fill=col,width=3 if k==89 else 2)
        pen.text((x,532),'0 s',fill='#cbd3d9',font=font)
        pen.text((x+560,532),'10 s',fill='#cbd3d9',font=font)
    for i in range(301):
        a=frame(87,i).crop((0,31,640,391))
        p=frame(89,i).crop((0,31,1280,391))
        b=p.crop((0,0,640,360))
        panel=base.copy()
        panel.paste(a,(0,40));panel.paste(b,(640,40))
        pen=ImageDraw.Draw(panel)
        pen.text((20,7),'V8.7    持续来尘',fill='#9fb9da',font=font)
        pen.text((660,7),'V8.9    持续来尘 + 阵风起砂',fill='#ffba6a',font=font)
        pen.text((1180,7),f'{i/30:.2f} s',fill='white',font=font)
        for x in (20+2*i,660+2*i):pen.line((x,444,x,531),fill='white',width=2)
        if i in [105,165,225,270]:panel.resize((960,420)).save(dest/f'check{i}.jpg',quality=94)
        event=Image.new('RGB',(1280,400),'#11191f')
        event.paste(p,(0,40))
        pen=ImageDraw.Draw(event)
        pen.text((18,7),f"V8.9    RGB      {i/30:.2f} s       近地峰值风速   {d['wind_peak'][i]:.1f} m/s",fill='white',font=font)
        pen.text((658,7),"EVIS    阈值 0.24",fill='#ffba6a',font=font)
        for wr,im in zip(streams,[panel,event,b]):wr.send(im.tobytes())
    for w in streams:w.close()
    for name in ('compare','events','rgb'):
        r=ff.read_frames(str(dest/(name+'.mp4')));next(r);assert sum(1 for _ in r)==301
        print(name,301)
if __name__=='__main__':
    data={k:series(k) for k in (87,88,89)}
    videos(data,summarize(data))
