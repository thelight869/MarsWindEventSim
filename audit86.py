"""Entrance regression on uncompressed RGB and saved optical depths, 30 Hz."""
from pathlib import Path
import numpy as np
from PIL import Image
import csv
def arrival(series,level,hold=3):
    hits=series>=level
    t=np.flatnonzero(np.convolve(hits.astype(int),np.ones(hold),'valid')==hold)
    return int(t[0]) if len(t) else -1

def audit(d):
    rows=[]
    for i,p in enumerate(sorted((d/'optical_depth').glob('*.npy'))):
        tau=np.load(p).astype('f')
        im=np.asarray(Image.open(d/'preview_frames'/(p.stem+'.png')))[31:,:640,:3]
        y=im.astype('f')@np.array([.2126,.7152,.0722],'f')
        if i==0: clear=y
        # Ten equal columns, no blur. Sky excludes the ridge.
        rows.append([np.mean(x[25:106].reshape(81,10,64),axis=(0,2)) for x in (tau,abs(y-clear))])
    return np.array(rows)
def check(a,channel,level,side=-1):
    times=np.array([arrival(x,level) for x in a[:,channel,:].T])
    t=times[::side]
    return times,bool(np.all(t>=0) and t[0]<t[1] and np.all(np.diff(t)>=0))
if __name__=='__main__':
    out=Path('outputs/inlet86');out.mkdir(exist_ok=True)
    for k in ('volume85d','volume86'):
        a=audit(Path('outputs')/k/'gust_front')
        assert len(a)==(211 if k=='volume85d' else 301)
        np.savetxt(out/(k+'.csv'),a.reshape(len(a),20),delimiter=',',header=','.join(x+str(i) for x in ('tau','rgb') for i in range(10)),comments='')
        for j,thresholds in enumerate(([.02,.04,.08],[2,4,8])):
            for level in thresholds:
                t,ok=check(a,j,level)
                print(k,j,level,t,ok)
                if level in (.04,4):assert ok==(k=='volume86'),(k,t)
