from density9 import *
def score(name):
 ref=np.genfromtxt('docs/storm-reference/phase-frames.csv',delimiter=',',names=True)
 ref=ref[np.rint(np.linspace(0,162,211)).astype(int)]
 a,b=[np.genfromtxt(Path('outputs')/k/'progress.csv',delimiter=',',names=True) for k in ['volume83',name]]
 with open(out/(name+'-gates.csv'),'w',newline='') as f:
  w=csv.writer(f);w.writerow('phase metric target old50 new50 old90 new90 worst_frame passed'.split())
  for j in range(1,8):
   m=ref['phase']==j
   for k in ['area','ridge','rock','sky']:
    primary=(k=='area' and j in (2,5,6)) or (k=='ridge' and j in (3,4)) or (k=='rock' and j in (6,7))
    z=100*abs(b[k][m]-ref[k][m])
    x,y=np.percentile(100*abs(a[k][m]-ref[k][m]),[50,90])
    t,u=np.percentile(z,[50,90])
    passed=(t<=x*.75 and u<=y+5) if primary else t<=x+5
    if primary or not passed: print(j,k,primary,round(x,2),round(t,2),passed)
    w.writerow([j,k,primary,x,t,y,u,np.flatnonzero(m)[z.argmax()],passed])
   if j>=6:
    for k in ['connected','width']:
     old,new=np.nanmedian(a[k][m]),np.nanmedian(b[k][m])
     w.writerow([j,k,False,old*100,new*100,'','','',new>=old-.05])
 print('input',np.genfromtxt(Path('outputs')/name/'gust_front/dynamics_samples.csv',delimiter=',',names=True)['volume_in'][-1])
def video(name):
 raw=ff.read_frames(sys.argv[2]);next(raw)
 ref=np.array([np.frombuffer(b,'u1').reshape(758,440,3)[100:550,12:410] for b in raw][:163])
 p=out/(name+'-compare.mp4')
 writer=ff.write_frames(str(p),(1424,496),fps=30,codec='libx264',quality=8,macro_block_size=1);writer.send(None)
 phases=np.genfromtxt('docs/storm-reference/phase-frames.csv',delimiter=',',names=True)['phase']
 for n in range(211):
  j=round(n*162/210)
  im=np.full((496,1424,3),(16,22,27),np.uint8)
  im[50:472,8:382]=cv.resize(ref[j],(374,422))
  cv.putText(im,f'Reference    Phase {int(phases[j])}',(15,32),0,.72,(255,220,142),1,cv.LINE_AA)
  for x,k,label in [(392,'volume83','V8.3'),(912,name,name)]:
   d=Path('outputs')/k/'gust_front'
   g=np.array(Image.open(d/'preview_frames'/f'{n:06d}.png').convert('RGB'))
   im[50:332,x:x+504]=cv.resize(g[31:,:640],(504,282))
   tau=np.load(d/'optical_depth'/f'{n:06d}.npy').astype('f')
   im[342:472,x:x+504]=cv.applyColorMap(cv.resize(np.clip(tau[95:260]*51,0,255).astype('uint8'),(504,130)),cv.COLORMAP_INFERNO)[:,:,::-1]
   cv.putText(im,f'{label}    {n/30:.2f} s',(x,32),0,.72,(140,225,225),1,cv.LINE_AA)
  cv.putText(im,'Lower strip: optical depth near horizon and terrain  |  black 0 to yellow 5+',(392,490),0,.48,(220,220,220),1,cv.LINE_AA)
  writer.send(im.tobytes())
  if n==164:Image.fromarray(im).resize((1068,372)).save(out/(name+'.jpg'))
 writer.close()
 v=ff.read_frames(str(p));next(v);assert sum(1 for _ in v)==211
if __name__=='__main__':
 score(sys.argv[1])
 video(sys.argv[1])
