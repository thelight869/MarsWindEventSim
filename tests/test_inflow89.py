import unittest
import json
import numpy as np
from pathlib import Path
from src.dynamics import ParticleDynamics
from src.volume import DustVolume

class RegionalInflow(unittest.TestCase):
    def test_sources(self):
        c=json.loads(Path('configs/volume89.json').read_text())
        c['dynamics']['field']={}
        dust=ParticleDynamics(c['dust'],c['dynamics'],42)
        v=DustVolume(dust,dict(c['volume'],lo=[-3,-2,0],hi=[3,2,3],onset=0,tilt=0,ramp=.05))
        initial=v.bed.sum()
        for speed in [6.8,20,6.8]:
            before,bed=v.added,v.bed_emitted
            for _ in range(5):v.step(1/30,speed,180,1)
            self.assertGreater(v.added-before,v.bed_emitted-bed)
            self.assertEqual(v.bed_emitted>bed,speed>14)
            self.assertAlmostEqual(v.bed_emitted,(initial-v.bed.sum())*v.h**2,places=5)
            self.assertAlmostEqual(v.added-v.lost,v.c.sum(dtype=float)*v.h**3,places=5)
        before=v.added
        v.step(.1,0,180,1)
        self.assertEqual(v.added,before)
