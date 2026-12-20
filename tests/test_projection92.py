import numpy as np
import unittest
from src.projection import project
from src.dynamics import ParticleDynamics
from src.volume import DustVolume

class ProjectionTests(unittest.TestCase):
    def test_uniform_and_compression(self):
        n=(20,12,10)
        air=np.ones(n,bool)
        v=np.zeros((*n,3),'f')
        v[...,0]=-6.8
        faces,p,_,after=project(v,air,np.zeros(n,'f'),34)
        self.assertEqual(abs(after).max(),0)
        self.assertTrue(np.all(faces[0]==-6.8))
        air[8:10,4:6,2:5]=False
        v[...,0]+=np.arange(20)[:,None,None]*.4
        faces,p,before,after=project(v,air,p,34)
        self.assertLess(np.linalg.norm(after),.1*np.linalg.norm(before))
        self.assertEqual(faces[0][8,4,2],0.)
    def test_transport(self):
        a=DustVolume(ParticleDynamics({}, {},42),dict(cell=.2,lo=[-2,-2,0],hi=[2,2,2],
            scheme='muscl',pressure_steps=34,tilt=0,onset=0,ramp=.1))
        for _ in range(30):
            a.step(1/30,5,180,1)
            self.assertGreaterEqual(a.c.min(),0)
        self.assertGreater(a.added,0.)
        self.assertAlmostEqual(a.added-a.lost,a.c.sum(dtype=float)*a.h**3,places=5)
