import unittest
import numpy as np
import torch
from lstm_autoencoder import LSTMAutoencoder,tensor,scores
from baselines import windows,evaluate
class LSTMTests(unittest.TestCase):
    def setUp(self): torch.set_num_threads(1); torch.manual_seed(42)
    def test_output_shape(self):
        self.assertEqual(LSTMAutoencoder()(torch.zeros(5,16,1)).shape,(5,16,1))
    def test_finite_scores(self):
        s=scores(LSTMAutoencoder(),np.zeros((7,16))); self.assertEqual(s.shape,(7,)); self.assertTrue(np.isfinite(s).all()); self.assertTrue((s>=0).all())
    def test_training_gradients(self):
        m=LSTMAutoencoder(); x=torch.randn(5,16,1); ((m(x)-x)**2).mean().backward(); self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
    def test_causal_window(self):
        x=np.arange(20)[:,None]; w=windows(x,16); np.testing.assert_array_equal(w[0],np.arange(16)); np.testing.assert_array_equal(w[-1],np.arange(4,20))
    def test_event_counts(self):
        d=evaluate([0,1,1,0,1],[0,0,1,0,0]); self.assertEqual((d['events'],d['events_hit'],d['delay_sum']),(2,1,1))
if __name__=='__main__': unittest.main()
