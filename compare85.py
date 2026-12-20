from compare84 import stats
from export8 import *
import csv
dest=Path('outputs/structure85')
dest.mkdir(exist_ok=True)
names=['volume84','volume85b','volume85c','volume85d']
phases=np.genfromtxt('docs/storm-reference/phase-frames.csv',names=True,delimiter=',')[np.rint(np.linspace(0,162,211)).astype(int)]['phase']
def read(p):return np.genfromtxt(p,names=True,delimiter=',')
def score(name):
    path=Path('outputs')/name
    d=path/'gust_front'
    if not (path/'progress.csv').exists(): analyse(name)
    b=read(path/'progress.csv')
    dyn=read(d/'dynamics_samples.csv')
    e=np.load(d/'events.npz')
    mask=np.zeros((211,194,346),bool)
    mask[np.rint(e['t']*.00003).astype(int),(e['y']*194./360).astype(int),(e['x']*346./640).astype(int)]=True
    print(name,dyn['volume_in'][-1],len(e['x']))
    def band(z):
        z=z[25:106,40:600].astype('f')
        return (cv.GaussianBlur(z,(0,0),1.5)-cv.GaussianBlur(z,(0,0),9)).std()
    a=[]
    for i in range(211):
        frame=np.array(Image.open(d/'preview_frames'/f'{i:06d}.png'))[31:,:640,:3]
        t=np.load(d/'optical_depth'/f'{i:06d}.npy')
        a.append([i,phases[i],band(cv.cvtColor(frame,cv.COLOR_RGB2GRAY)),band(t),*stats(mask[i]),*[b[k][i] for k in ('area','connected','width','ridge','rock','sky')]])
    header='frame phase texture tau_detail active right isolated largest area connected width ridge rock sky'.split()
    a=np.array(a)
    np.savetxt(dest/(name+'.csv'),a,delimiter=',',header=','.join(header),comments='')
    with open(dest/(name+'-phases.csv'),'w',newline='') as f:
        w=csv.writer(f);w.writerow(['stat']+header)
        for j in range(1,8):
            m=a[phases==j]
            for stat,v in [('first',m[0]),('median',np.nanmedian(m,0)),('p90',np.nanpercentile(m,90,axis=0)),('last',m[-1])]:
                w.writerow([stat,*v])
            if j in (5,6,7):print(j,np.round(np.nanmedian(m,0)[[2,4,6,7,8,12,13]],4))
def movie():
    writer=ff.write_frames(str(dest/'four.mp4'),(1280,784),fps=30,codec='libx264',quality=8,macro_block_size=1)
    writer.send(None)
    for i in range(211):
        canvas=Image.new('RGB',(1280,784),'#101318')
        for j,name in enumerate(names):
            x,y=j%2*640,j//2*392
            frame=Image.open(Path('outputs')/name/'gust_front/preview_frames'/f'{i:06d}.png')
            canvas.paste(frame.crop((0,31,640,391)),(x,y+32))
            title=['A   V8.4','B   No optical folds','C   Patch inflow','D   Patch inflow + MUSCL'][j]
            ImageDraw.Draw(canvas).text((x+14,y+8),f'{title}     {i/30:.2f} s     Phase {int(phases[i])}',fill='white')
        writer.send(canvas.tobytes())
        if i in [120,155,200]:canvas.resize((880,539)).save(dest/f'frame{i}.jpg',quality=94)
    writer.close()
    reader=ff.read_frames(str(dest/'four.mp4'));next(reader);assert sum(1 for _ in reader)==211
if __name__=='__main__':
    for arg in sys.argv[1:]:
        if arg=='movie':movie()
        else:score(arg)
