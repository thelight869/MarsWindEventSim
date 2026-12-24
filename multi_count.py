import numpy as np
for v in ['light01','light02']:
 e=np.concatenate([np.load('outputs/'+v+'/10/part%d.npy'%k) for k in [210,225]])
 e=e[(e['t']>6800000)&(e['t']<=7300000)]
 x,y=e['x'],e['y']
 c=(x>=256)&(x<384)&(y>=25)&(y<105)
 print(v,len(e),sum(y>=240),sum(c))
