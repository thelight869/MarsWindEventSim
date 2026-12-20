import unittest,json,itertools
from pathlib import Path
import numpy as np
from src.inlet import plan_inlet
from src.dynamics import ParticleDynamics
from audit86 import check

class InletTests(unittest.TestCase):
    def setUp(self):
        self.c=json.loads(Path('configs/volume85d.json').read_text())
    def test_projection(self):
        for angle in [0,180]:
            for fov in [60,88,105]:
                self.c['camera']['hfov']=fov
                c=plan_inlet(self.c,[angle])
                sign=1 if angle else -1
                v=c['volume']
                edge=v['hi' if sign>0 else 'lo'][0]
                # Independent pinhole check at the inner cell boundary.
                for y,z in itertools.product([-5.5,13],[-1,6]):
                    depth=((y+5.3)*8.3-(z-1.45)*.1)/np.hypot(8.3,.1)
                    self.assertGreater(sign*edge-.25,depth*np.tan(np.deg2rad(fov/2)))
                self.assertEqual(plan_inlet(c,[angle]),c)
                dust=ParticleDynamics(c['dust'],c['dynamics'],42)
                dust.step(0,6.8,angle,1)
                self.assertFalse(dust.airborne.any())
                self.assertTrue((dust.position[:,0]*sign>=sign*edge-.25).all())
                dust._replenish_outflow(np.arange(dust.count),6.8,angle)
                self.assertTrue((dust.position[:,0]*sign>=sign*edge-.25).all())
        self.assertEqual(self.c['volume']['hi'][0],10)
    def test_reject_wrong_sector(self):
        for angles in ([0,180],[90],[270],[]):
            with self.assertRaises(ValueError):plan_inlet(self.c,angles)
    def test_edge_detection(self):
        a=np.zeros((20,2,10))
        for i in range(10):a[i+2:,:,9-i]=1
        self.assertTrue(check(a,0,.5)[1])
        a[0:4,:,7]=1
        self.assertFalse(check(a,0,.5)[1])
