import unittest
import numpy as np
from src.dynamics import SpatialWind
class Transport(unittest.TestCase):
 def test_advect(self):
  c=dict(turbulence_m_s=1)
  old=SpatialWind(c,42)
  new=SpatialWind(dict(c,eddy_current_xy_m_s=[7,0],eddy_advection_fraction=.85),42)
  np.testing.assert_allclose(old.sample([[0,0,1]],1,7,0),new.sample([[5.95,0,1]],1,7,0))
