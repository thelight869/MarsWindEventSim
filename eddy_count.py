import numpy as np
for v in ['light02','sgs01','sgs02']:
 for a,b in [(2.7,3.3),(6.8,7.3)]:
    from pathlib import Path
    path=Path('outputs')/v/'10'
    files=[path/f'part{k}.npy' for k in range(15*(int(a*2)+1),15*(int(b*2)+2),15)]
    if not files[-1].exists():continue
    e=np.concatenate([np.load(f) for f in files]);e=e[(e['t']>a*1e6)&(e['t']<=b*1e6)]
    x,y=e['x'],e['y']
    c=(x>=256)&(x<384)&(y>=25)&(y<105)
    print(v,a,len(e),sum(y>=240),sum(c))
