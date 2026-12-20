"""Check spatial holes and interior texture on archived raw frames, no rendering."""
from export8 import Path,cv,Image,np
import csv,sys
out=Path('outputs/region90')
def longest(mask):
    spans=np.flatnonzero(np.diff(np.r_[0,mask,0])).reshape(-1,2)
    return max(spans,key=lambda p:p[1]-p[0],default=(0,0))
def local(k):
    p=Path('outputs')/('volume'+k)/'gust_front'
    rows=[]
    for path in sorted((p/'optical_depth').glob('*.npy')):
        i=int(path.stem)
        a=1-np.exp(-np.load(path).astype('f')[25:105])
        cols=a.reshape(80,5,128).mean((0,2))
        # Compare equal-opacity patches. Median within-patch contrast suppresses isolated edges.
        def tiles(x):
            return x.reshape(4,20,32,20).transpose(0,2,1,3).reshape(-1,400)
        m=tiles(a).mean(1)
        sel=(m>=.25)&(m<.75)
        score=np.nan
        if sel.sum()>=8:
            rgb=np.asarray(Image.open(p/'preview_frames'/f'{i:06}.png'))[56:136,:640,:3]
            y=rgb.astype('f')@np.array([.2126,.7152,.0722],'f')
            band=cv.GaussianBlur(y,(0,0),1.)-cv.GaussianBlur(y,(0,0),4.)
            score=np.median(tiles(band)[sel].std(1))
        rows.append([i,*cols,sel.sum(),score])
    a=np.array(rows)
    np.savetxt(out/f'local{k}.csv',a,delimiter=',',header='frame,left,lmid,center,rmid,right,tiles,texture',comments='')
    cols=a[:,1:6]
    print(k,'middle below 5%',longest((cols[:,2]<.05)&(np.arange(len(a))>=120)&(np.arange(len(a))<211)))
    print('both sides dusty',longest((cols[:,2]<.05)&(cols[:,0]>.1)&(cols[:,4]>.1)))
    print('texture',np.isfinite(a[:,-1]).sum(),np.nanmedian(a[:,-1]),'t5',cols[150].round(4))
if __name__=='__main__':
    for k in sys.argv[1:]:local(k)
