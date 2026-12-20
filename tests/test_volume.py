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

    def test_front_limits_and_gate(self):
        profile=dict(center=0,width=1,inner_delay=0,outer_delay=0,gradient=0,
                     peak=.5,sigma=.4,tail=1,amplitude=0)
        with self.assertRaises(ValueError):
            make(front_profile=dict(profile,width=0))
        a=make(front_profile=profile,tilt=0)
        b=make(tilt=0)
        for t in [0,.5,1,4]:
            a.time=b.time=t
            np.testing.assert_allclose(a.supply(0,-1,1),b.supply(0,-1,1))
        profile['amplitude']=2
        a.time=b.time=.5
        np.testing.assert_allclose(a.supply(0,-1,1),3*b.supply(0,-1,1))

class FoldTests(unittest.TestCase):
    def test_fold_inventory_and_motion(self):
        a=make(fold_strength=.72)
        a.c[a.open]=1
        b=a.optical_field()
        self.assertTrue((b>=0).all())
        self.assertTrue(np.allclose(b.sum(),a.c.sum()))
        self.assertTrue(np.array_equal(b,a.optical_field()))
        a.travel[0]=1
        self.assertFalse(np.allclose(b,a.optical_field()))
        self.assertTrue(np.array_equal(a.c,a.open))

    def test_fold_off(self):
        a=make()
        self.assertIs(a.optical_field(),a.c)
        with self.assertRaises(ValueError):make(fold_strength=-1)
