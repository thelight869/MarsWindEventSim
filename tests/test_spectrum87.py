import unittest,json
import numpy as np
from pathlib import Path
from src.dynamics import SpatialWind,ParticleDynamics
from src.volume import DustVolume

def config():
    return json.loads(Path('configs/volume87.json').read_text())

class SpectrumTests(unittest.TestCase):
    def test_velocity(self):
        c=config()['dynamics']['field']
        a=SpatialWind(c,42)
        self.assertEqual(a.waves.shape,(3,12))
        np.testing.assert_allclose((a.waves.T*a.amplitudes).sum(1),0,atol=1e-12)
        self.assertAlmostEqual((np.sum(a.amplitudes**2)/2)**.5,.9)
        np.testing.assert_array_equal(a.waves,SpatialWind(c,42).waves)
        with self.assertRaises(ValueError):SpatialWind(dict(c,turbulence_bands=[[0,1,2,3]]),42)

    def test_tracer(self):
        c=config()
        fields=[]
        for turbulent in (False,True):
            field=dict(c['dynamics']['field'],turbulence_m_s=.9 if turbulent else 0,
                       gust_fronts=[],obstacles=[],thermal_updrafts=[],aloft_wind={},
                       shear_length_m=0,decay_length_m=0)
            dust=ParticleDynamics(c['dust'],dict(c['dynamics'],field=field),42)
            v=DustVolume(dust,dict(c['volume'],lo=[-6,-3,0],hi=[6,3,5],settling=0))
            x,y,z=v.xyz.T
            v.c[:]=np.exp(-((x-3)**2+y*y+(z-2.5)**2)/.6).reshape(v.c.shape)
            mass=v.c.sum(dtype=float)
            for _ in range(24):v.step(1/30,6.8,180,0,True)
            self.assertGreaterEqual(v.c.min(),0)
            self.assertLess(abs(v.c.sum(dtype=float)/mass-1),1e-5)
            r=v.xyz-np.average(v.xyz,axis=0,weights=v.c.ravel())
            fields.append((r.T*v.c.ravel())@r/mass)
        self.assertGreater(np.linalg.norm(fields[1]-fields[0]),.01)
if __name__=='__main__':unittest.main()
