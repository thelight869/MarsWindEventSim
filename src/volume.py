"""Conservative transport of a coarse extinction field in world coordinates."""
import numpy as np



class DustVolume:
    def __init__(self, dust, cfg):
        self.cfg = cfg
        profile = cfg.get("front_profile")
        if profile:
            keys = ("center","width","inner_delay","outer_delay","gradient",
                    "peak","sigma","tail","amplitude")
            if (any(not np.isfinite(profile.get(k,np.nan)) for k in keys)
                    or min(profile["width"],profile["sigma"]) <= 0
                    or min(profile["tail"],profile["amplitude"]) < 0
                    or not 0 <= profile.get("bed_load",0) <= 1 or abs(profile["gradient"]) > 1):
                raise ValueError("Invalid dust front profile")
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
        self.second = cfg.get("scheme","upwind") == "muscl"
        if cfg.get("scheme","upwind") not in ("upwind","muscl"):
            raise ValueError("Unknown transport scheme")
        self.patch_seed = cfg.get("patch_seed")
        self.patch_cache = {}
        self.bed_source = cfg.get("wind_erosion")
        if self.bed_source:
            self.critical = dust.threshold
            self.ref_height = dust.ref_height
            self.lift_rate = dust.rate
            self.bed_emitted = 0.
            self.bed = np.full(self.c.shape[:2],float(self.bed_source["optical_stock"]))
            if not np.isfinite(self.bed).all() or self.bed.min()<0:
                raise ValueError("Invalid bed stock")
            # Find terrain-adjacent fluid cells. Never lift from the tops of obstacles.
            iz = self.open.argmax(axis=2)
            x,y = np.indices(iz.shape)
            self.ground_index = x,y,iz
            xyz = self.xyz.reshape(self.c.shape+(3,))[self.ground_index].copy()
            self.surface = self.floor.reshape(self.c.shape)[:,:,0]
            self.erodible = self.open.any(axis=2)&(xyz[:,:,2]-self.surface<=self.h+1e-6)
            xyz[:,:,2] = self.surface+self.ref_height
            self.probes = xyz.reshape(-1,3)
        self.response = cfg.get("dust_response")
        if self.response is not None:
            r = self.response
            times = [r[k] for k in ("rise_s","decay_s","inflow_rise_s","inflow_decay_s")]
            if (not self.bed_source or not cfg.get("regional_inflow") or
                    not np.isfinite(times).all() or min(times)<=0 or
                    not 0 < r["stop_ratio"] <= 1):
                raise ValueError("Invalid dust response")
            self.active = np.zeros_like(self.bed,dtype=bool)
            self.activity = np.zeros_like(self.bed)
            self.loads = {}
        self.pressure_steps = int(cfg.get("pressure_steps",0))
        if self.pressure_steps:
            self.pressure = np.zeros_like(self.c)
        self.travel = np.zeros(2)
        self.fold = float(cfg.get("fold_strength",0))
        if not 0 <= self.fold <= 1:
            raise ValueError("Invalid fold strength")
        if self.fold:
            rng = np.random.default_rng(cfg.get("fold_seed",42))
            self.modes = rng.normal(size=(18,4)).astype("f")*[1.6,2.4,5.2,3.]
            self.modes[:6,:3] *= .46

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
        if self.pressure_steps:
            from .projection import project
            air = self.v.copy()
            air[...,2] += self.settle
            faces,self.pressure,before,after = project(air,self.open,self.pressure,self.pressure_steps)
            self.divergence_rms = tuple(float(np.sqrt(np.mean(x[self.open]**2))/self.h) for x in (before,after))
            self.faces = []
            self.boundary = []
            self.face_rate = 0.
            for j,field in enumerate(faces):
                u = np.moveaxis(field,j,0)
                if j==2:
                    ok=np.moveaxis(self.open,j,0)
                    u[1:-1]-=self.settle*(ok[1:]&ok[:-1])
                    u[0]-=self.settle*ok[0]
                    u[-1]-=self.settle*ok[-1]
                np.moveaxis(self.v[...,j],j,0)[:]=.5*(u[:-1]+u[1:])
                self.face_rate+=max(u.max(),0)-min(u.min(),0)
                self.boundary.append((u[0],u[-1]))
                self.faces.append((np.maximum(u[1:-1],0),np.minimum(u[1:-1],0)))
        if self.bed_source:
            ref = self.field.sample(self.probes,self.time,speed,angle,self.surface.ravel())
            self.ref_speed = np.linalg.norm(ref[:,:2],axis=1).reshape(self.bed.shape)
            self.excess = np.maximum((self.ref_speed/self.critical)**2-1.,0.)
        self.last = self.time
        self.controls = speed,angle

    def inlet_patches(self, axis):
        """Correlated inlet fluctuations in physical coordinates, independent of dt."""
        shape = np.moveaxis(self.c,axis,0).shape[1:]
        field = 0.
        for level,(span,height,period) in enumerate(((2.2,1.05,.72),(.82,.49,.31))):
            k,f = divmod(self.time/period,1.)
            for index,weight in ((int(k),1-f),(int(k)+1,f)):
                key = axis,level,index
                if key not in self.patch_cache:
                    self.patch_cache.pop((axis,level,index-2),None)
                    rng = np.random.default_rng([self.patch_seed,axis,level,index])
                    u,v = [(np.arange(n)+.5)*self.h/l for n,l in zip(shape,(span,height))]
                    i,j = u.astype(int),v.astype(int)
                    a = rng.normal(size=(i[-1]+2,j[-1]+2))
                    b = a[i]+(u-i)[:,None]*(a[i+1]-a[i])
                    self.patch_cache[key] = b[:,j]+(v-j)*(b[:,j+1]-b[:,j])
                field = field + weight*self.patch_cache[key]/np.hypot(f,1-f)
        return np.exp(np.clip(.88*field,-2,2))

    def supply(self, axis, end, strength):
        # A tilted leading edge reaches the distant part of the scene first.
        p = np.take(self.xyz.reshape(self.c.shape+(3,)),end,axis=axis)
        y,z = p[...,1-axis],p[...,2]
        # Regional suspended dust can cross the boundary below the local
        # erosion threshold. Its actual flux still uses the inlet velocity.
        if self.bed_source and not self.cfg.get("regional_inflow",False):
            # Suspended load upstream, distinct from finite local sediment.
            # The inflow concentration saturates with excess shear proxy.
            excess = np.take(self.excess,end,axis=axis)[:,None]
            agl = np.maximum(z-np.take(self.surface,end,axis=axis)[:,None],0.)
            return (strength*self.cfg["extinction"]*(-np.expm1(-excess))*
                    np.exp(-agl/3.)*self.inlet_patches(axis))
        phase = self.time-self.cfg.get("onset",0)+self.cfg.get("tilt",.17)*(y-9)
        profile = self.cfg.get("front_profile")
        if profile:
            # A curved front: weakly delayed lateral flank, independently
            # varying arrival of the outer and central portions of the flow.
            outer = .5*(1+np.tanh((y-profile["center"])/profile["width"]))
            phase -= profile["outer_delay"]*outer + profile["inner_delay"]*(1-outer)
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
        if profile:
            # Keep the trailing supply nonzero and load the gust head.
            head = np.exp(-.5*((phase-profile["peak"])/profile["sigma"])**2)
            # Redistribute a fraction of the inflow toward the bed.
            # z and lateral distance refer to the physical inlet.
            if profile.get("bed_load",0):
                height = np.maximum(z-self.floor.reshape(self.c.shape).take(end,axis=axis),0)
                mix = profile["bed_load"]*(1-outer)
                texture *= 1-mix+mix*6*np.exp(-height/.45)
            texture *= (profile["tail"]+profile["amplitude"]*head)
            texture *= 1+profile["gradient"]*np.tanh((y-profile["center"])/profile["width"])
        envelope = strength*self.cfg.get("extinction",.23)*gate*np.exp(-np.maximum(z,0)/6)
        if self.patch_seed is None:
            return envelope*texture
        # Retain only the scalar budget of the control, not its spatial pattern.
        sign = 1 if end==0 else -1
        edge = self.boundary[axis][end] if self.pressure_steps else np.take(self.v[...,axis],end,axis=axis)
        u = np.maximum(0,sign*edge)*np.take(self.open,end,axis=axis)
        patch = envelope*self.inlet_patches(axis)
        total = (u*patch).sum()
        return patch*((u*envelope*texture).sum()/total) if total else np.zeros_like(patch)

    def _response_step(self,dt,axis,heading,strength):
        # Activity is a bed-scale rate, not a mass or an image-space mask.
        r = self.response
        ratio = self.ref_speed/self.critical
        self.active[:] = ((ratio>1) | (self.active & (ratio>r["stop_ratio"]))) & self.erodible
        target = self.lift_rate*np.where(self.active,np.maximum(ratio**2-r["stop_ratio"]**2,0),0)
        tau = np.where(target>self.activity,r["rise_s"],r["decay_s"])
        # Exact mean rate over this interval with frozen forcing.
        weight = -np.expm1(-dt/tau)
        mean = target + (self.activity-target)*weight*tau/dt
        self.activity += (target-self.activity)*weight
        # No spontaneous lifting in truly still air.
        rate = np.maximum(mean,0)*np.minimum(1,ratio/r["stop_ratio"])
        end = 0 if heading[axis]>0 else -1
        target = self.supply(axis,end,strength)
        load = self.loads.setdefault((axis,end),np.zeros_like(target))
        tau = np.where(target>load,r["inflow_rise_s"],r["inflow_decay_s"])
        load += (target-load)*(-np.expm1(-dt/tau))
        return rate

    def step(self, dt, speed, angle, strength, closed=False):
        if dt < 0 or strength < 0 or not np.isfinite([dt,speed,angle,strength]).all():
            raise ValueError("Invalid volume step")
        heading = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
        inlet_axis = np.argmax(abs(heading))
        if self.time-self.last >= self.cfg.get("refresh_interval_s",.09999) or (speed,angle)!=self.controls:
            self.refresh(speed,angle)
        # Bound the maximum outward face flux, including explicit diffusion.
        rate = (np.maximum(self.v.max((0,1,2)),0)-np.minimum(self.v.min((0,1,2)),0)).sum()/self.h+self.settle/self.h+6*self.diff/self.h**2
        if self.pressure_steps:
            rate=(self.face_rate+self.settle)/self.h+6*self.diff/self.h**2
        courant = .60 if self.second or self.patch_seed is not None else .95
        n = max(1,int(np.ceil(rate*dt/courant)))
        self.travel += dt*speed*heading
        if self.response is not None and dt==0:
            return
        for _ in range(n):
            if self.bed_source and not closed:
                rate = (self.lift_rate*self.excess if self.response is None
                        else self._response_step(dt/n,inlet_axis,heading,strength))
                release = self.bed*(-np.expm1(-rate*strength*dt/n))*self.erodible
                self.bed -= release
                self.c[self.ground_index] += release/self.h
                amount = float(release.sum())*self.h**2
                self.bed_emitted += amount
                self.added += amount
            if self.second:
                initial = self.c.copy()
                old_in,old_out = self.added,self.lost
            self._advance(dt/n/self.h,inlet_axis,heading,strength,closed)
            if self.second:
                # SSP-RK2 with frozen wind and source over each substep.
                self._advance(dt/n/self.h,inlet_axis,heading,strength,closed)
                self.c[:] = .5*(initial+self.c)
                self.added = .5*(old_in+self.added)
                self.lost = .5*(old_out+self.lost)
            self.time += dt/n

    def _advance(self,fac,inlet_axis,heading,strength,closed):
        change = np.zeros_like(self.c)
        for axis,(pos,neg) in enumerate(self.faces):
            c = np.moveaxis(self.c,axis,0)
            d = np.moveaxis(change,axis,0)
            ok = np.moveaxis(self.open,axis,0)
            if self.second:
                # Minmod: no reconstruction at extrema, walls or boundaries.
                slope = np.zeros_like(c)
                delta = c[1:]-c[:-1]
                l,r = delta[:-1],delta[1:]
                slope[1:-1] = .25*(np.sign(l)+np.sign(r))*np.minimum(abs(l),abs(r))*(ok[:-2]&ok[1:-1]&ok[2:])
                flux = pos*(c[:-1]+slope[:-1])+neg*(c[1:]-slope[1:])
            else:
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
                edge = self.boundary[axis][end] if self.pressure_steps else np.moveaxis(self.v[...,axis],axis,0)[end]
                u = sign*edge*ok[end]
                outflow = np.maximum(-u,0)*c[end]
                d[end] -= outflow
                self.lost += float(outflow.sum())*fac*self.h**3
                if axis == inlet_axis and sign*heading[axis] > 0:
                    concentration = (self.supply(axis,end,strength) if self.response is None
                                     else self.loads[axis,end])
                    inlet = np.maximum(u,0)*concentration
                    d[end] += inlet
                    self.added += float(inlet.sum())*fac*self.h**3
        self.c += fac*change
    def optical_field(self):
        # World-space fluctuations transported by the mean wind, conserving integrated extinction.
        if not self.fold or not self.c.any():
            return self.c
        x,y,z = self.xyz.astype("f").T
        x -= self.travel[0]
        y -= self.travel[1]
        z += .13*np.sin(.8*x+.6*y+.35*self.time)
        field = np.zeros_like(x)
        for a,b,d,phi in self.modes.astype("f"):
            field += np.sin(a*x+b*y+d*z+phi)
        layer = self.c*np.exp(np.clip(field.reshape(self.c.shape)*(self.fold/3),-1.6,1.6))
        return layer*float(self.c.sum(dtype=float)/layer.sum(dtype=float))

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
        field = self.optical_field().ravel()
        for z,pix,ids in layers:
            integral[int(round(z/dz+.5)),pix] = field[ids]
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
