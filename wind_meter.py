"""Ideal fixed-world 3D anemometer. Call after wind scaling and before dust settling."""
import numpy as np
from itertools import product
class WindMeter:
 def __init__(self,fluid,point=(0.,-5.,1.45),origin=(-40.,-10.,-2.),h=.125):
    self.point=np.array(point)
    self.weights=[]
    for axis in range(3):
        q=(self.point-origin)/h-.5
        q[axis]+=.5
        i=np.floor(q).astype(int)
        d=q-i
        nodes=[]
        for ofs in product((0,1),repeat=3):
            idx=i+ofs
            prev=idx.copy();prev[axis]-=1
            if (prev<0).any() or (idx>=fluid.shape).any() or not (fluid[tuple(prev)] and fluid[tuple(idx)]):raise ValueError('Probe touches a wall or domain boundary')
            nodes.append((tuple(idx),float(np.prod(np.where(ofs,d,1-d)))))
        self.weights.append(nodes)
 def sample(self,faces):
    return [sum(a[idx]*w for idx,w in nodes) for a,nodes in zip(faces,self.weights)]
