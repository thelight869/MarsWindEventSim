from hf02metrics import *
from analyze96 import op,rgb,hdr,depth
import time
def times(slow):
 if slow:return np.r_[np.arange(2701000,3300001,1000),np.arange(6701000,7300001,1000)]
 return np.rint(np.arange(1,1201)*1e6/120).astype(int)
if __name__=='__main__':
 frames=sorted(set(np.rint(np.r_[times(False),times(True)]*1920/1e6).astype(int)))
 folder=d/'rgb';folder.mkdir(exist_ok=True)
 old=-1
 for j in frames:
    i=(j+63)//64
    if i!=old:
        p=d/f'{i:03}.npy'
        for _ in range(4000):
            if p.exists():break
            time.sleep(.5)
        block=np.load(p,mmap_mode='r');old=i
    a=-np.expm1(-block[(j-1)%64]);op.opacity=lambda *args:a
    pic=op.composite(rgb,hdr.copy(),depth,[1],None)[0]
    assert cv.imwrite(str(folder/f'{j}.png'),pic[:,:,::-1],[cv.IMWRITE_PNG_COMPRESSION,1])
 print(len(frames))
