import unittest,json
import numpy as np
from pathlib import Path
from src.dynamics import ParticleDynamics
from src.volume import DustVolume

def model():
    c=json.loads(Path('configs/volume91response.json').read_text())
    c['dynamics']['field']={}
    dust=ParticleDynamics(c['dust'],c['dynamics'],42)
    return DustVolume(dust,dict(c['volume'],lo=[-4,-2,0],hi=[4,2,4],tilt=0,onset=0,ramp=.05))

class TimeResponse(unittest.TestCase):
    def test_hysteresis(self):
        a=model()
        a.step(0,13,180,1)
        a.step(.1,13,180,1)
        self.assertEqual(a.bed_emitted,0)
        stock=a.bed.sum()*a.h**2
        for _ in range(30):a.step(1/30,18,180,1)
        q=2*((18/14)**2-.82**2)
        self.assertAlmostEqual(a.activity.max(),q*(1-np.exp(-1/.85)))
        a.step(.2,13,180,1)
        self.assertTrue(a.active.all())
        x=a.activity.copy()
        a.step(.3,9,180,1)
        self.assertFalse(a.active.any())
        np.testing.assert_allclose(a.activity,x*np.exp(-.3/1.8))
        before=a.added
        a.step(.2,0,180,1)
        self.assertEqual(before,a.added)
        self.assertAlmostEqual(a.bed.sum()*a.h**2+a.bed_emitted,stock,places=6)
        self.assertAlmostEqual(a.added-a.lost,a.c.sum(dtype=float)*a.h**3,places=4)
    def test_step_size(self):
        vals=[]
        for hz in [30,120]:
            a=model()
            for speed in [18,8]:
                for _ in range(hz):a.step(1/hz,speed,180,1)
            vals.append(a.bed_emitted)
        self.assertAlmostEqual(*vals,places=6)
    def test_inlet_decay(self):
        a=model()
        a.step(.1,6.8,180,1)
        b=a.loads[0,-1].copy()
        self.assertGreater(b.max(),0)
        a.step(.2,6.8,180,0)
        np.testing.assert_allclose(a.loads[0,-1],b*np.exp(-.2/2))
