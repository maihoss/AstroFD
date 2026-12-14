import unittest
import numpy as np
from baselines import windows,runs,evaluate
class BaselineTests(unittest.TestCase):
    def test_causal_windows(self):
        a=np.column_stack([np.arange(5),np.full(5,99)])
        np.testing.assert_array_equal(windows(a,3),[[0,1,2],[1,2,3],[2,3,4]])
    def test_runs_boundaries(self):
        self.assertEqual(runs([1,1,0,1]),[(0,2),(3,4)])
        self.assertEqual(runs([0,0]),[])
    def test_no_point_adjustment(self):
        r=evaluate([0,1,1,1,0],[1,0,1,0,0]); self.assertEqual((r['tp'],r['fp'],r['fn'],r['tn']),(1,1,2,1)); self.assertEqual((r['events_hit'],r['delay_sum']),(1,1))
    def test_no_predictions(self):
        r=evaluate([0,1,1],[0,0,0]); self.assertEqual(r['events_hit'],0); self.assertEqual(r['fn'],2)
if __name__=='__main__': unittest.main()
