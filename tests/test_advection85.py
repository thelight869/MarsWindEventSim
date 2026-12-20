import unittest
import numpy as np
from src.volume import DustVolume
from src.dynamics import ParticleDynamics

def make(scheme,**kw):
    return DustVolume(ParticleDynamics({}, {},42),dict(cell=.1,lo=[-3,-.4,0],hi=[3,.4,1.6],
        diffusion=0,settling=0,scheme=scheme,**kw))

def trace(scheme,shear):
    a=make(scheme)
    def wind(p,t,speed,angle,floor):
        v=np.zeros_like(p)
        v[:,0]=speed*(1+shear*(p[:,2]-.8))
        return v
    a.field.sample=wind
    x=a.xyz[:,0].reshape(a.c.shape)
    a.c[:]=np.exp(-((x+1.2)/.32)**2)
    mass=a.c.sum(dtype=float)
    def moments():
        m=a.c.sum((0,1))
        center=(x*a.c).sum((0,1))/m
        return center, np.mean((((x-center)**2)*a.c).sum((0,1))/m)
    start,w=moments()
    for _ in range(30):a.step(1/30,1,0,0,True)
    end,width=moments()
    before=a.c.copy()
    for _ in range(5):a.step(1/30,0,0,0,True)
    np.testing.assert_array_equal(a.c,before)
    assert a.c.min()>=0 and abs(a.c.sum(dtype=float)/mass-1)<1e-5
    return abs(end.mean()-start.mean()-1),end[-1]-end[0],width-w

class AdvectionTests(unittest.TestCase):
    def test_shift_shear_stop(self):
        for shear in (0,.6,-.6):
            vals=[trace(s,shear) for s in ('upwind','muscl')]
            for err,diff,spread in vals:
                self.assertLess(err,.1)
                self.assertLess(abs(diff-1.5*shear),.1)
            self.assertLess(vals[1][2],vals[0][2])

    def test_equal_inflow(self):
        for angle in (0,180,90,270):
            a,b=[make(s,patch_seed=42,onset=0,ramp=.1,tilt=0) for s in ('upwind','muscl')]
            for _ in range(8):
                for v in (a,b):
                    v.step(1/30,3,angle,1)
                    self.assertGreaterEqual(v.c.min(),0)
                    self.assertAlmostEqual(v.added-v.lost,v.c.sum(dtype=float)*v.h**3,places=5)
                self.assertAlmostEqual(a.added,b.added,places=6)
            self.assertGreater(b.added,0)

    def test_mask_and_budget(self):
        a=make('muscl',patch_seed=17)
        a.open[30,:,:]=False
        a.c[22:27,:,4:8]=1
        initial=a.c.sum(dtype=float)
        for _ in range(20):
            a.step(1/30,2,0,0,closed=True)
        self.assertGreaterEqual(a.c.min(),0)
        self.assertEqual(a.c[30:].max(),0)
        self.assertLess(abs(a.c.sum(dtype=float)/initial-1),1e-5)

    def test_patch_continuity(self):
        a=make('muscl',patch_seed=83)
        a.time=.31-1e-7
        left=a.inlet_patches(0)
        a.time=.31+1e-7
        right=a.inlet_patches(0)
        np.testing.assert_allclose(left,right,rtol=1e-5)
        self.assertGreater(right.std(),0)
        self.assertFalse(np.allclose(right,make('muscl',patch_seed=17).inlet_patches(0)))

if __name__=='__main__':
    for shear in (0,.6,-.6):
        for scheme in ('upwind','muscl'):print(scheme,shear,*trace(scheme,shear))
    unittest.main()
