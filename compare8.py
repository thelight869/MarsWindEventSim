"""Compare normalized progress (not synchronized physical times)."""
from export8 import *
import csv
base=Path('outputs')/sys.argv[1]
r=np.genfromtxt('docs/storm-reference/phase-frames.csv',delimiter=',',names=True)
s=np.genfromtxt(base/'progress.csv',delimiter=',',names=True)
v=ff.read_frames(sys.argv[2]);next(v)
ref=np.array([np.frombuffer(b,'u1').reshape(758,440,3)[100:550,12:410] for b in v][:163])
assert len(ref)==len(r)==163 and len(s)==211
dest=base/'reference.mp4'
movie=ff.write_frames(str(dest),(1120,600),fps=30,codec='libx264',quality=8,macro_block_size=1)
movie.send(None)
def text(im,x,y,label,color=(222,226,232),sz=.57):
    cv.putText(im,label,(x,y),0,sz,color,1,cv.LINE_AA)
idx=np.rint(np.linspace(0,162,len(s))).astype(int)
with open(base/'phases.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['phase','metric','ref_start','ref_end','sim_start','sim_end','peak_abs_gap'])
    for phase in range(1,8):
        valid=r['phase'][idx]==phase
        for k in ['area','ridge','rock','sky','width','connected']:
            a,b=r[k][idx][valid],s[k][valid]
            delta=abs(a-b)
            w.writerow([phase,k,a[0],a[-1],b[0],b[-1],np.nanmax(delta) if np.isfinite(delta).any() else ''])
            if k=='area':print(phase,np.round([a[0],a[-1],b[0],b[-1]],2))
for i,j in enumerate(idx):
    im=np.full((600,1120,3),(18,23,30),np.uint8)
    rgb=np.array(Image.open(base/'gust_front/preview_frames'/f'{i:06}.png').convert('RGB'))[31:,:640]
    im[56:506,12:410]=ref[j]
    im[56:431,438:1105]=cv.resize(rgb,(667,375))
    text(im,12,33,f'Reference    {j/30:.2f} s')
    text(im,438,33,f'Isaac Sim    {i/30:.2f} s      /      phase {int(r[j]["phase"])} of 7')
    for n,(label,k) in enumerate([('Terrain detail loss','area'),('Ridge contrast','ridge'),('Rock contrast','rock')]):
        x=440+n*222
        text(im,x,462,label,sz=.51)
        text(im,x,492,f'{r[j][k]:.0%}',(245,190,98))
        text(im,x+90,492,f'{s[i][k]:.0%}',(97,220,214))
    text(im,12,546,'Reference',(245,190,98))
    text(im,160,546,'Simulation',(97,220,214))
    text(im,440,546,'Normalized timeline   /   different terrain and camera geometry',sz=.5)
    cv.rectangle(im,(12,570),(1104,577),(50,65,75),-1)
    cv.rectangle(im,(12,570),(12+round(1092*i/210),577),(97,220,214),-1)
    movie.send(im.tobytes())
    if i==126: Image.fromarray(im).save(base/'check.jpg')
movie.close()
stream=ff.read_frames(str(dest));next(stream);assert sum(1 for _ in stream)==211
