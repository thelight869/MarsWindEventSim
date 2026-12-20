"""Preflight for lateral gusts. Fit upstream source outside every declared view."""
import itertools
from copy import deepcopy
import numpy as np

def plane(camera,sign):
    eye=np.asarray(camera['position'],float)
    forward=np.asarray(camera['target'],float)-eye
    forward/=np.linalg.norm(forward)
    right=np.cross(forward,[0.,0.,1.])
    right/=np.linalg.norm(right)
    # Positive on the exterior of the chosen side of the viewing frustum.
    normal=sign*right-forward*np.tan(np.deg2rad(camera['hfov'])/2)
    if not np.isfinite(normal).all() or not 0<camera['hfov']<180:
        raise ValueError('Invalid lateral view')
    return eye,normal

def plan_inlet(config,angles,views=None,margin=1.):
    """Return an independent, fixed world domain for one lateral wind sector."""
    c=deepcopy(config)
    views=views or [c['camera']]
    a=np.deg2rad(np.asarray(angles,float))
    if not a.size or not np.isfinite(a).all() or not np.isfinite(margin) or margin<0:
        raise ValueError('Expected finite directions and nonnegative margin')
    up=-np.stack([np.cos(a),np.sin(a)],axis=-1).reshape(-1,2)
    axis=int(np.argmax(abs(up[0])))
    s=int(np.sign(up[0,axis]))
    if np.any(s*up[:,axis]<=abs(up[:,1-axis])+1e-8):
        raise ValueError('Split experiments at changes of upstream face')
    v=c['volume']; h=v['cell']
    dyn=c['dynamics']; feed=dyn['background_inflow']
    lo=np.array(v['lo'],float); hi=lo+np.ceil((np.array(v['hi'])-lo)/h)*h
    width=max(h,feed['boundary_strip_m'])
    corners=np.array(list(itertools.product(*zip(lo,hi))))
    corners[:,axis]=0
    bound=max(s*lo[axis],s*hi[axis])
    for camera in views:
        eye,n=plane(camera,1)
        if abs((n-plane(camera,-1)[1])[axis])<.30:
            raise ValueError('Axial flow is not a lateral entry')
        if n[axis]*s<=0: eye,n=plane(camera,-1)
        coeff=n[axis]*s
        if coeff<.15: raise ValueError('Wind too nearly axial for lateral entry')
        bound=max(bound,width+(margin*np.linalg.norm(n)-np.min((corners-eye)@n))/coeff)
    base=lo[axis] if s>0 else -hi[axis]
    edge=s*(base+np.ceil((bound-base)/h)*h)
    if abs(edge-(hi if s>0 else lo)[axis])>50:
        raise ValueError('Excessive upstream buffer; review scene bounds')
    v['hi' if s>0 else 'lo'][axis]=float(edge)
    dyn['domain_m'][2*axis+int(s>0)]=float(edge)
    c['dust']['origin'][axis]=float(edge-s*width/2)
    c['dust']['spread'][axis]=width/2
    feed['initialize_across_domain']=False
    dyn['initial_airborne_fraction']=0.
    cross=1-axis
    if dyn['domain_m'][2*cross]<lo[cross] or dyn['domain_m'][2*cross+1]>hi[cross]:
        raise ValueError('Particle domain exceeds validated transverse bounds')
    return c
