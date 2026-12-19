import unittest
import numpy as np
from types import SimpleNamespace
from src.volume import DustVolume
from src.dynamics import ParticleDynamics


def make(h=.2, **cfg):
    dust = ParticleDynamics({}, {},42)
    return DustVolume(dust,dict(cell=h,lo=[-2,-2,0],hi=[2,2,2],stride=1,**cfg))


class VolumeTests(unittest.TestCase):
    def test_closed(self):
        a=make()
        a.c[4:7,6:9,2:5]=1
        for _ in range(70):
            a.step(1/30,2,0,0,closed=True)
        self.assertGreaterEqual(a.c.min(),0)
        self.assertLess(abs(a.c.sum()-27)/27,1e-5)

    def test_balance_and_direction(self):
        for angle in [0,180]:
            a=make(tilt=0,ramp=.1)
            for _ in range(18):
                a.step(1/30,2,angle,1)
            self.assertGreater(a.added,0)
            self.assertLess(abs(a.added-a.lost-a.c.sum()*a.h**3)/a.added,1e-5)
            self.assertGreater(a.c[0 if angle==0 else -1].mean(),0)
            self.assertLess(a.c[-1 if angle==0 else 0].mean(),.01)

    def test_axial_clip(self):
        cam=SimpleNamespace(eye=np.array([0.,0.,.5]),basis=np.eye(3),tan_half_fov=.5)
        for h in [.2,.1]:
            a=make(h)
            a.c.fill(1)
            depth=np.full((5,5),.8)
            depth[2,2]=.3
            t=a.integrate(cam,depth)
            self.assertAlmostEqual(t[2,2],.3,places=5)
            self.assertAlmostEqual(t[2,0],.8*np.sqrt(1+.4**2),places=5)
            a.c[:,:,:round(1/h)]=0
            self.assertEqual(a.integrate(cam,depth)[2,2],0)

    def test_no_supply(self):
        a=make()
        a.step(.2,0,0,1)
        self.assertEqual(a.c.max(),0)


    def test_crosswind(self):
        a=make(tilt=0,ramp=.1)
        for _ in range(9):
            a.step(1/30,3,90,1)
        self.assertGreater(a.c[:,0].mean(),0)
        self.assertEqual(a.c[:,-1].max(),0)

    def test_solid_and_budget(self):
        dust=ParticleDynamics({},dict(field=dict(obstacles=[dict(center_xy_m=[0,0],radius_m=.6)])),42)
        a=DustVolume(dust,dict(cell=.2,lo=[-2,-2,0],hi=[2,2,2],tilt=0,ramp=.1))
        for _ in range(60):
            a.step(1/30,3,180,1)
        self.assertTrue((~a.open).any())
        self.assertEqual(a.c[~a.open].max(),0)
        self.assertLess(abs(a.c.sum()*a.h**3-a.added+a.lost)/a.added,1e-5)
