from mstorm_common import *
import subprocess,json
e,t=stream(240)
def check(tag,center,slow):
 p=out/f'MVP-Storm-{tag}.mp4'
 ends=np.arange(2000,10000001,2000) if slow else frames
 ix=np.r_[0,t.searchsorted(ends,'right')]
 v=cv.VideoCapture(str(p));assert v.isOpened() and v.get(cv.CAP_PROP_FPS)==120
 score=[]
 for i,end in enumerate(ends):
    ok,pic=v.read()
    assert ok
    if ix[i+1]-ix[i]<300 or i<1 or i+2>=len(ends) or i%11:continue
    rgb=pic[40:400,:640,::-1].astype('f');ev=pic[40:400,640:,::-1].astype('f')
    se=[];sr=[]
    for j in [i-1,i,i+1]:
        z=event_image(e[ix[j]:ix[j+1]],(360,640))
        se.append(np.abs(ev-z).mean())
        moment=(ends[j]+ends[j-1])/2 if center else ends[j]
        ref=photo(240,round(moment*1920/1e6))
        sr.append(np.abs(rgb-ref).mean())
    score.append([*sr,*se])
 assert not v.read()[0];v.release()
 z=np.asarray(score)
 print(tag,len(ends),len(z),z.mean(0),flush=True)
 for a in [z[:,:3],z[:,3:]]:assert a.mean(0).argmin()==1
if __name__=='__main__':
 for tag in sys.argv[1:]:check(tag,tag.startswith('center'),'2ms' in tag)
