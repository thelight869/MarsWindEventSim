from export8 import *
import csv
root=Path("outputs/volume84")
def stats(mask):
    y,x=np.where(mask)
    if not len(x):return [0,np.nan,np.nan,np.nan]
    _,_,s,_=cv.connectedComponentsWithStats(mask.astype("uint8"),8)
    cells=s[1:,4]
    return [len(x),(x>=173).mean(),(cells==1).sum()/len(x),cells.max()/len(x)]
def run():
    analyse('volume84')
    ref=np.genfromtxt('docs/storm-reference/phase-frames.csv',names=True,delimiter=',')[np.rint(np.linspace(0,162,211)).astype(int)]
    dirs=[Path('outputs')/v/'gust_front' for v in ['volume83','volume84']]
    maps=[]
    for d in dirs:
        e=np.load(d/'events.npz')
        mask=np.zeros((211,194,346),bool)
        mask[np.rint(e['t']*.00003).astype(int),(e['y']*.538889).astype(int),(e['x']*.540625).astype(int)]=True
        maps.append(mask)
    writer=ff.write_frames(str(root/'compare.mp4'),(1280,784),fps=30,codec='libx264',quality=8,macro_block_size=1)
    writer.send(None)
    with open(root/'detail.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow('version frame phase texture tau_detail active right isolated largest'.split())
        for i in range(211):
            img=Image.new('RGB',(1280,784),'#15171b')
            for j,d in enumerate(dirs):
                pic=Image.open(d/'preview_frames'/f'{i:06d}.png').convert('RGB')
                img.paste(pic.crop((0,31,1280,391)),(0,j*392+32))
                ImageDraw.Draw(img).text((12,8+j*392),f'V8.{3+j}     RGB                                             {i/30:.2f} s     Phase {int(ref["phase"][i])}                                                   EVIS   C=0.24',fill='white')
                tau=np.load(d/'optical_depth'/f'{i:06d}.npy').astype('f')
                gray=cv.cvtColor(np.array(pic)[31:,:640],cv.COLOR_RGB2GRAY).astype('f')
                def band(a):
                    q=a[25:106,40:600]
                    return (cv.GaussianBlur(q,(0,0),1.5)-cv.GaussianBlur(q,(0,0),9)).std()
                w.writerow([83+j,i,ref['phase'][i],band(gray),band(tau),*stats(maps[j][i])])
            writer.send(img.tobytes())
            if i==155:img.resize((800,490)).save(root/'check.jpg')
    writer.close()
    reader=ff.read_frames(str(root/'compare.mp4'));next(reader);assert sum(1 for _ in reader)==211
    a=np.genfromtxt(root/'detail.csv',delimiter=',',names=True)
    for v,d in zip([83,84],dirs):
        b=np.genfromtxt(d.parent/'progress.csv',delimiter=',',names=True)
        for phase in (2,5,6,7):
            m=ref['phase']==phase
            z=a[(a['phase']==phase)&(a['version']==v)]
            print(v,phase,np.round([np.median(b['area'][m]),np.median(b['rock'][m]),b['sky'][m][-1]]+[np.nanmedian(z[k]) for k in a.dtype.names[3:]],4))
if __name__=='__main__':run()
