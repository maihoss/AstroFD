import unittest
import numpy as np
from hybrid import fuse,persistence,EPS
from baselines import evaluate
class TestHybrid(unittest.TestCase):
    def test_fusion_symmetric(self):
        a=np.array([0.,1.,5.]); b=np.array([2.,4.,1.]); np.testing.assert_allclose(fuse(a,b,[2,3]),fuse(b,a,[3,2]))
    def test_zero_floor(self):
        self.assertTrue(np.isfinite(fuse([0,1],[0,0],[EPS,EPS])).all())
    def test_isolated_spike(self):
        np.testing.assert_array_equal(persistence([0,9,0,0,0,0],3,5),np.zeros(6))
    def test_three_of_five(self):
        np.testing.assert_array_equal(persistence([3,0,4,0,5,0],3,5),[0,0,0,0,3,0])
    def test_causal(self):
        a=np.arange(20.); b=a.copy(); b[10:]=1000; np.testing.assert_array_equal(persistence(a,3,5)[:10],persistence(b,3,5)[:10])
    def test_no_point_adjustment(self):
        d=evaluate([0,1,1,1,0],[0,0,1,0,0]); self.assertEqual((d['tp'],d['fn'],d['events_hit']),(1,2,1))
if __name__=='__main__': unittest.main()
