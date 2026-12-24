import numpy as np
g=np.load('outputs/mvpstorm/ground.npz')['solid']
def ground_level(y):
 q=(y+10)*8-.5
 i=int(q);a=q-i
 return float(np.mean(g[319:321,i]*(1-a)+g[319:321,i+1]*a))
agl=1.45-ground_level(-5)
locations=[(0.,-5.,1.45),(0.,19.7,ground_level(19.7)+agl)]
