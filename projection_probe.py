"""Approximate pressure projection of the volume air velocity (grid units)."""
import torch as np

def divergence(faces):
    return sum(np.diff(f,axis=j) for j,f in enumerate(faces))

def project(v,fluid,pressure,steps):
    # Open exterior (zero ghost pressure); impermeable terrain and rock faces.
    faces=[]
    masks=[]
    for axis in range(3):
        u=np.moveaxis(v[...,axis],axis,0)
        valid=np.moveaxis(fluid,axis,0)
        face=np.empty((len(u)+1,*u.shape[1:]),dtype=np.float32,device=v.device)
        mask=np.empty_like(face,dtype=np.bool)
        mask[1:-1]=valid[:-1]&valid[1:]
        mask[0],mask[-1]=valid[0],valid[-1]
        face[1:-1]=(u[:-1]+u[1:])*.5
        face[0],face[-1]=u[0],u[-1]
        faces.append(np.moveaxis(face*mask,0,axis))
        masks.append(np.moveaxis(mask,0,axis))
    source=divergence(faces)
    # Damped heavy-ball iteration for the positive graph Laplacian.
    p=pressure.clone()
    previous=p.clone()
    degree=np.zeros_like(p)
    for j,mask in enumerate(masks):
        d=np.moveaxis(degree,j,0)
        m=np.moveaxis(mask,j,0)
        d+=m[:-1]
        d+=m[1:]
    for _ in range(steps):
        r=-source-degree*p
        for j in range(3):
            x,y=np.moveaxis(p,j,0),np.moveaxis(r,j,0)
            y[:-1]+=x[1:]
            y[1:]+=x[:-1]
        q=p+.24*r+.77*(p-previous)
        previous,p=p,q*fluid
    for j,face in enumerate(faces):
        x,u=np.moveaxis(p,j,0),np.moveaxis(face,j,0)
        u[1:-1]-=x[1:]-x[:-1]
        u[0]-=x[0]
        u[-1]+=x[-1]
        face*=masks[j]
    return faces,p,source,divergence(faces)
