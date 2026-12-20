from export8 import *
from src.events import event_image
import csv,sys,time,subprocess
from benchmark_dust import score
root=Path('outputs/event97')
runs=['92r','97coarse','97ref','97fine','97avg']
def folder(name):return Path('outputs')/('volume'+name)/'gust_front'
def read(p):return np.genfromtxt(p,delimiter=',',names=True,encoding='utf8')
def stream(name):
    e=np.load(folder(name)/'events.npz')
    a,b,c,t=[e[k] for k in 'xypt']
    bounds=np.rint(np.arange(301)*1e6/30).astype(int)
    idx=np.searchsorted(t,bounds,side='right')
    assert idx[-1]==len(t) and np.all(t[1:]>=t[:-1]) and np.isin(t,bounds).all()
    assert np.array_equal(np.diff(idx),read(folder(name)/'replay.csv')['events'][1:])
    q=[]
    for i,(l,r) in enumerate(zip(idx,idx[1:])):
        m=np.zeros((194,346),'uint8')
        m[(b[l:r]*194./360).astype(int),(a[l:r]*346./640).astype(int)]=1
        cells=cv.connectedComponentsWithStats(m,connectivity=8)[2][1:,4]
        n=int(m.sum())
        q.append([i+1,r-l,n,(cells==1).sum()/n if n else np.nan,cells.max()/n if n else np.nan])
    return np.array(q)
def encode(name):
    dst=folder(name).parent/'rgb-events.mp4'
    w=ff.write_frames(str(dst),(1280,391+1),fps=30,codec='libx264',quality=8,macro_block_size=1)
    w.send(None)
    for i in range(1,301):
        pic=Image.open(folder(name)/'preview_frames'/f'{i:06d}.png').convert('RGB')
        frame=Image.new('RGB',(1280,392),'#171922');frame.paste(pic,(0,1))
        draw=ImageDraw.Draw(frame)
        draw.text((12,4),f'{name}    RGB      {i/30:.3f} s',font_size=18,fill='#ffdfa8')
        draw.text((652,4),'EVIS    33.33 ms',font_size=18,fill='#a7e3f4')
        w.send(np.asarray(frame).tobytes())
    w.close()
    check(dst)
def check(p):
    reader=ff.read_frames(str(p))
    info=next(reader)
    assert sum(1 for _ in reader)==300
    print(p,info['size'],flush=True)
def montage():
    p=root/'rgb-events.mp4'
    w=ff.write_frames(str(p),(1280,1568),fps=30,codec='libx264',quality=8,macro_block_size=1);w.send(None)
    labels=['1.00 m    coarse','0.50 m    reference','0.25 m    fine','0.25 m    averaged to 0.50 m']
    for i in range(1,301):
        frame=Image.new('RGB',(1280,1568),'#171922')
        draw=ImageDraw.Draw(frame)
        for j,name in enumerate(runs[1:]):
            y=j*392
            with Image.open(folder(name)/'preview_frames'/f'{i:06d}.png') as pic:frame.paste(pic.crop((0,31,1280,391)),(0,y+32))
            draw.text((12,y+5),f'{labels[j]}     |    RGB     {i/30:.3f} s',fill='#ffdfa8',font_size=18)
            draw.text((654,y+5),f'EVIS     33.33 ms     |    {int(data[name][i-1,1]):,} events',fill='#9ee1ee',font_size=18)
        w.send(np.asarray(frame).tobytes())
    w.close();check(p)
data={}
for name in runs:
    for _ in range(4500):
        if (folder(name)/'metrics.csv').exists() or name=='92r':break
        time.sleep(3)
    data[name]=stream(name)
    if name!='92r':
        encode(name)
        if not (Path('docs/storm-reference/benchmarks')/name).exists():score(name)
    print('verified',name,flush=True)
with open(root/'summary.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow('group events n500 iso500 largest500 iso_after2 largest_after2'.split())
    for name,q in data.items():
        b=q[(q[:,2]>=500)&(q[:,2]<1500)]
        w.writerow([name,q[:,1].sum(),len(b),*np.nanmedian(b[:,3:],0),*np.nanmedian(q[60:,3:],0)])
with open(root/'paired.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow('left right n left_largest right_largest right_smaller'.split())
    for k,j in [('97ref','97fine'),('97avg','97fine'),('97coarse','97ref'),('92r','97ref')]:
        a,b=data[k],data[j]
        sel=(a[:,2]>=500)&(a[:,2]<1500)&(b[:,2]>=500)&(b[:,2]<1500)
        w.writerow([k,j,int(sel.sum()),np.median(a[sel,4]),np.median(b[sel,4]),np.mean(b[sel,4]<a[sel,4])])
subprocess.run([sys.executable,'benchmark_dust.py'],check=True)
montage()
