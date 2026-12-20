import unittest,json
import numpy as np
from pathlib import Path
from src.dynamics import ParticleDynamics
from src.volume import DustVolume

class ErosionTests(unittest.TestCase):
    def make(self):
        c=json.loads(Path('configs/volume88.json').read_text())
        c['dynamics']['field']={}
        dust=ParticleDynamics(c['dust'],c['dynamics'],42)
        return DustVolume(dust,dict(c['volume'],lo=[-3,-2,0],hi=[3,2,3]))
    def test_response(self):
        yields=[]
        for speed in (0,6.8,14,16,20,24):
            v=self.make()
            initial=v.bed.sum()*v.h**2
            for _ in range(6):v.step(1/30,speed,180,1)
            yields.append(v.bed_emitted)
            self.assertAlmostEqual(initial-v.bed.sum()*v.h**2,v.bed_emitted,places=6)
            self.assertAlmostEqual(v.added-v.lost,v.c.sum(dtype=float)*v.h**3,places=5)
            self.assertGreaterEqual(v.bed.min(),0.)
            if speed==20:
                before=v.added
                v.step(.1,0,180,1)
                self.assertEqual(before,v.added)
                self.assertGreater(v.c.sum(),0)
        self.assertEqual(yields[:3],[0,0,0])
        self.assertTrue(np.all(np.diff(yields[2:])>0))
        print('0.2s stock fraction',np.array(yields)/initial)
