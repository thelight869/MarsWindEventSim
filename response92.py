from report87 import *
from regression90 import compare
from PIL import ImageFont
k='92'
base=folder(k).parent
def movie(source=k):
    font=ImageFont.truetype(__import__('os').environ.get('MARS_CJK_FONT','DejaVuSans.ttf'),18)
    d=np.genfromtxt(folder(source)/'dynamics_samples.csv',names=True,delimiter=',')
    p=base/'rgb-events.mp4'
    wr=ff.write_frames(str(p),(1280,408),fps=30,codec='libx264',quality=8,macro_block_size=1)
    wr.send(None)
    for i in range(301):
        img=Image.new('RGB',(1280,408),'#101920')
        img.paste(frame(k,i).crop((0,31,1280,391)),(0,48))
        pen=ImageDraw.Draw(img)
        pen.text((18,10),f"RGB    /    {i/30:05.2f} s        近地峰值风速  {d['wind_peak'][i]:.1f} m/s",font=font,fill='#ffcf9a')
        pen.text((658,10),'EVIS    /    阈值 0.24',font=font,fill='#c7e7f3')
        pen.text((1060,10),'区域沙暴   ·   HDR 回放' if k=='92r' else '区域沙暴   ·   输运测试',font=font,fill='#ced9e0')
        wr.send(img.tobytes())
        if i in [105,165,201,240]:img.resize((800,255)).save(base/f'check{i}.jpg',quality=95)
    wr.close()
    r=ff.read_frames(str(p));next(r);assert sum(1 for _ in r)==301
    print('decoded',301,flush=True)
def response():
    a=np.array([volume('91response',i)[0].sum(2)*.5 for i in range(0,301,3)])
    b=np.array([volume(k,i)[0].sum(2)*.5 for i in range(0,301,3)])
    assert a.shape==b.shape==(101,160,80)
    np.savetxt(base/'response.csv',np.c_[np.arange(101)*.1,a[:,80,20],b[:,80,20],a.mean((1,2)),b.mean((1,2))],delimiter=',',header='seconds,old_mid,new_mid,old_mean,new_mean',comments='')
    for g in [a,b]:
        p=g[:,80,20]
        print('point',p[60:76].round(3),'rise/drop',np.diff(p).max(),-np.diff(p).min())
        print('peak',p.max(),'time>8',.1*(p>=8).sum(),'gap',(p[46:62]<.05).sum()/10)
        print('regional peak slopes p50/p90',np.percentile(abs(np.diff(g,axis=0)).max(axis=0),[50,90]),'highest',g.max(),'end coverage',(g[-1]>.1).mean())
    d=np.genfromtxt(folder(k)/'dynamics_samples.csv',names=True,delimiter=',')
    print('bed and input',d['bed_emitted'][-1],d['upstream'][-1])
    print('pilot total estimated from last stock (not input)',np.genfromtxt('outputs/region90/regional.csv',names=True,delimiter=',')['inventory'][-1])
if __name__=='__main__':
    movie()
    response()
    analyze(k)
    compare([87,88,89,'91response',k])
