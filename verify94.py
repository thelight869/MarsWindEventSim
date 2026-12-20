from export8 import *
import csv,hashlib
root=Path('outputs/event94')
rows=list(csv.DictReader(open(root/'frames.csv')))
for i,r in enumerate(rows):
    with Image.open(root/'rgb'/f'{i:05d}.png') as im:
        assert hashlib.sha256(im.tobytes()).hexdigest()==r['rgb_hash']
for h in [30,120,240]:
    a=np.load(root/f'sim{h}.npz')
    t=a['t']
    x=(a['x']*346./640).astype(int)
    y=(a['y']*194./360).astype(int)
    bounds=np.searchsorted(t,np.rint(np.arange(301)*1e6/30),side='right')
    z=[]
    for l,r in zip(bounds,bounds[1:]):
        m=np.zeros((194,346),'uint8')
        m[y[l:r],x[l:r]]=1
        b=cv.connectedComponentsWithStats(m,connectivity=8)[2][1:,4]
        if 500<=b.sum()<1500:z.append([(b==1).sum()/b.sum(),b.max()/b.sum()])
    print(h,len(z),np.median(z,0),len(np.unique(t)))
