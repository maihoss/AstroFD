import unittest
import numpy as np
import torch
from transformer_autoencoder import TransformerAutoencoder,scores
from baselines import windows,evaluate
class TestTransformer(unittest.TestCase):
    def setUp(self): torch.set_num_threads(1); torch.manual_seed(42); self.model=TransformerAutoencoder()
    def test_shapes(self):
        x=torch.randn(3,16,1); y,w=self.model(x,attention=True); self.assertEqual(y.shape,x.shape); self.assertEqual(w.shape,(3,2,16,16)); torch.testing.assert_close(w.sum(-1),torch.ones(3,2,16))
    def test_gradient(self):
        x=torch.randn(3,16,1); ((self.model(x)-x)**2).mean().backward(); self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in self.model.parameters()))
    def test_scores(self):
        x=np.ones((5,16),dtype=np.float32); s=scores(self.model,x); self.assertEqual(s.shape,(5,)); self.assertTrue(np.isfinite(s).all() and (s>=0).all())
    def test_window_alignment(self):
        x=np.arange(20)[:,None]; a=windows(x,16); np.testing.assert_array_equal(a[:,-1],np.arange(15,20))
    def test_event_metric(self):
        m=evaluate([0,1,1,0,1],[0,0,1,1,0]); self.assertEqual((m['events'],m['events_hit'],m['fp'],m['delay_sum']),(2,1,1,1))
if __name__=='__main__': unittest.main()
