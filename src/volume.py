"""Conservative transport of a coarse extinction field in world coordinates."""
import numpy as np



class DustVolume:
    def __init__(self, dust, cfg):
        self.cfg = cfg
        self.h = h = float(cfg.get("cell", .2))
        self.lo = np.array(cfg.get("lo", [-10, -5, -1]), float)
        hi = np.array(cfg.get("hi", [10, 13, 6]), float)
        if (self.lo.shape != (3,) or hi.shape != (3,) or not np.isfinite(h)
                or not np.isfinite([hi,self.lo]).all() or h <= 0 or np.any(hi <= self.lo)):
            raise ValueError("Invalid volume bounds")
        if (cfg.get("ramp", .65) <= 0 or cfg.get("duration", 4) <= 0
                or int(cfg.get("stride", 4)) < 1 or cfg.get("extinction", .23) < 0):
            raise ValueError("Invalid volume bounds")
        shape = np.ceil((hi-self.lo)/h).astype(int)
        self.c = np.zeros(shape, np.float32)
        self.xyz = (np.indices(shape).reshape(3,-1).T+.5)*h+self.lo
        self.floor = dust._ground(self.xyz)
        z = self.xyz[:,2]-self.floor
        blocked = z <= 0
        self.field = dust.field
        for center,radius,*_ in self.field.obstacles:
            blocked |= ((self.xyz[:,:2]-center)**2).sum(1)+z*z < radius**2
        self.open = ~blocked.reshape(shape)
        self.time = self.added = self.lost = 0.
        self.last = -1.
        self.settle = cfg.get("settling", .006)
        self.diff = cfg.get("diffusion", .025)
        self.weight = cfg.get("fraction", .8)
        if min(self.diff,self.settle,self.weight) < 0 or self.weight > 1:
            raise ValueError("Invalid volume parameters")
        self.ray_cache = None

    def refresh(self, speed, angle):
        v = self.field.sample(self.xyz,self.time,speed,angle,self.floor)
        v[:,2] -= self.settle
        self.v = v.reshape(self.c.shape+(3,)).astype('f')
        self.faces = []
        for axis in range(3):
            w = np.moveaxis(self.v[...,axis],axis,0)
            ok = np.moveaxis(self.open,axis,0)
            face = .5*(w[:-1]+w[1:])*(ok[:-1]&ok[1:])
            self.faces.append((np.maximum(face,0),np.minimum(face,0)))
        self.last = self.time
        self.controls = speed,angle

    def supply(self, axis, end, strength):
        # A tilted leading edge reaches the distant part of the scene first.
        p = np.take(self.xyz.reshape(self.c.shape+(3,)),end,axis=axis)
        y,z = p[...,1-axis],p[...,2]
        phase = self.time-self.cfg.get("onset",0)+self.cfg.get("tilt",.17)*(y-9)
        duration = self.cfg.get("duration",4.)
        width = self.cfg.get("ramp",.65)
        gate = np.clip(np.minimum(phase,duration-phase)/width,0,1)
        gate = gate*gate*(3-2*gate)
        texture = 1+.22*np.sin(y*1.4+z*2+phase*3)+.15*np.sin(y*3-z*4+phase*6)
        if self.cfg.get("structured",False):
            # Coherent folds enter at the boundary; no camera coordinates.
            cross = y if axis==0 else p[...,0]
            fold = .35*np.sin(.8*cross+2.8*phase+.7*z)
            band = np.sin(2.5*z+.52*cross+fold+1.8*phase)
            streak = np.sin(5*z+.82*cross+2*fold-3*phase)
            texture *= (1+.63*band)*(1+.38*streak)
        return strength*self.cfg.get("extinction",.23)*gate*texture*np.exp(-np.maximum(z,0)/6)

    def step(self, dt, speed, angle, strength, closed=False):
        if dt < 0 or strength < 0 or not np.isfinite([dt,speed,angle,strength]).all():
            raise ValueError("Invalid volume step")
        heading = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
        inlet_axis = np.argmax(abs(heading))
        if self.time-self.last >= .09999 or (speed,angle)!=self.controls:
            self.refresh(speed,angle)
        # Bound the maximum outward face flux, including explicit diffusion.
        rate = (np.maximum(self.v.max((0,1,2)),0)-np.minimum(self.v.min((0,1,2)),0)).sum()/self.h+self.settle/self.h+6*self.diff/self.h**2
        n = max(1,int(np.ceil(rate*dt/.95)))
        for _ in range(n):
            change = np.zeros_like(self.c)
            fac = dt/n/self.h
            for axis,(pos,neg) in enumerate(self.faces):
                c = np.moveaxis(self.c,axis,0)
                d = np.moveaxis(change,axis,0)
                ok = np.moveaxis(self.open,axis,0)
                flux = pos*c[:-1]+neg*c[1:]
                flux += self.diff/self.h*(c[:-1]-c[1:])*(ok[:-1]&ok[1:])
                d[:-1] -= flux
                d[1:] += flux
                if closed:
                    continue
                if axis==2:
                    dep = self.settle*c[1:]*(~ok[:-1])
                    d[1:] -= dep
                    self.lost += float(dep.sum())*fac*self.h**3
                for end,sign in [(0,1),(-1,-1)]:
                    u = sign*np.moveaxis(self.v[...,axis],axis,0)[end]*ok[end]
                    outflow = np.maximum(-u,0)*c[end]
                    d[end] -= outflow
                    self.lost += float(outflow.sum())*fac*self.h**3
                    if axis == inlet_axis and sign*heading[axis] > 0:
                        inlet = np.maximum(u,0)*self.supply(axis,end,strength)
                        d[end] += inlet
                        self.added += float(inlet.sum())*fac*self.h**3
            self.c += fac*change
            self.time += dt/n

    def integrate(self, optics, depth):
        # Isaac's distance_to_image_plane is axial, not radial.
        stride = int(self.cfg.get("stride",4))
        h,w = depth.shape
        key = (optics.eye.tobytes(),optics.basis.tobytes(),h,w,optics.tan_half_fov)
        if self.ray_cache is None or key!=self.ray_cache[0]:
            yy,xx = np.mgrid[:h:stride,:w:stride]
            f = w/(2*optics.tan_half_fov)
            rays = np.stack(((xx+stride/2-w/2)/f,(h/2-yy-stride/2)/f,np.ones_like(xx)),axis=-1)@optics.basis.T
            norm = np.linalg.norm(rays,axis=-1)
            dz = self.h/(2*norm.max())
            far = np.linalg.norm(np.maximum(abs(self.lo-optics.eye),abs(self.lo+self.h*np.array(self.c.shape)-optics.eye)))
            layers = []
            for z in np.arange(.5*dz,far,dz):
                ijk = np.floor((optics.eye-self.lo+z*rays)/self.h).astype(int)
                valid = ((ijk>=0)&(ijk<self.c.shape)).all(-1)
                if valid.any():
                    ids = np.ravel_multi_index(tuple(ijk[valid].T),self.c.shape)
                    layers.append((z,np.flatnonzero(valid).astype('i'),ids.astype('i')))
            self.ray_cache = key,layers,norm.astype('f'),dz
        _,layers,norm,dz = self.ray_cache
        tau = np.zeros((h,w),'f')
        limit = np.where(np.isfinite(depth)&(depth>0),depth,np.inf)
        # Integrate on each ray first. Sample cumulative extinction at
        # each full-resolution depth before interpolating neighbouring rays.
        if not layers:
            return tau
        count = int(round(layers[-1][0]/dz+.5))
        integral = np.zeros((count+1,norm.size),'f')
        for z,pix,ids in layers:
            integral[int(round(z/dz+.5)),pix] = self.c.ravel()[ids]
        integral *= (norm.ravel()*dz)
        np.cumsum(integral,axis=0,out=integral)
        depth_index = np.minimum(limit/dz,count)
        k = np.minimum(depth_index.astype('i'),count-1)
        frac = depth_index-k
        def neighbors(size, n):
            u = np.clip((np.arange(size)+.5)/stride-.5,0,n-1)
            i = u.astype('i')
            return [(i,1-(u-i)),(np.minimum(i+1,n-1),u-i)]
        for row,wy in neighbors(h,norm.shape[0]):
            for col,wx in neighbors(w,norm.shape[1]):
                ij = row[:,None]*norm.shape[1]+col
                tau += wy[:,None]*wx*((1-frac)*integral[k,ij]+frac*integral[k+1,ij])
        return tau
