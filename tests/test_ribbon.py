import unittest
from src.dynamics import ParticleDynamics
import numpy as np
class TestRibbon(unittest.TestCase):
 def test_upstream_and_initial(self):
  cfg=dict(background_inflow=dict(fraction=1,initialize_across_domain=True,ribbon_fraction=1,ribbon_y_m=[-4,-2]))
  d=ParticleDynamics(dict(capacity=100),cfg,42)
  p=d.step(0,6.8,180,1)
  self.assertTrue(np.all((p[:,1]>=-4)&(p[:,1]<=-2)))
  d._replenish_outflow(np.arange(100),6.8,180)
  self.assertTrue(np.all((d.position[:,1]>=-4)&(d.position[:,1]<=-2)))
  self.assertTrue(np.all(d.position[:,0]>=d.domain[1]-.15))
 def test_bounds(self):
  with self.assertRaises(ValueError):
   ParticleDynamics({},dict(background_inflow=dict(ribbon_y_m=[4,-2])),42)
