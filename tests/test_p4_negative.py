import unittest
import numpy as np
import torch
from experiments.kr27k.p4_negative import draw
from clipflow.retrieval.two_tower import contrast,sequence
from clipflow.retrieval.tower_variants import Variant


class NegativeTests(unittest.TestCase):
    def test_repeat_and_empty(self):
        u=np.array([0,0,0,1,1])
        v=np.array([1,2,2,3,4])
        y=np.array([0,1,0,1,1])
        n=draw(u,v,y,np.array([0,1,2]),np.random.default_rng(42))
        np.testing.assert_array_equal(n[0],np.ones(8))
        self.assertTrue((n[1:]==-1).all())

    def test_hardness_and_mask(self):
        torch.manual_seed(42)
        m=Variant('base')
        neg=torch.randint(0,8,(4,8,3),dtype=torch.int32)
        key=m.encode_item(neg[:,0],None)
        q=torch.randn(4,32,requires_grad=True)
        valid=torch.tensor([True,False,True,True])
        soft,_=contrast(m,q,key,neg,valid,False)
        hard,diag=contrast(m,q,key,neg,valid,True)
        self.assertGreaterEqual(hard.item(),soft.item())
        self.assertGreaterEqual(diag[1].item(),diag[2].item())
        hard.backward()
        self.assertEqual(q.grad[1].abs().sum().item(),0)

    def test_reverse_and_padding(self):
        tags=sequence([np.array([0,1,2]),np.array([],np.int32)],np.arange(3)[:,None])
        self.assertEqual(tags[0,:4].tolist(),[3,2,1,0])
        m=Variant('attention')
        z=m.encode_user(torch.arange(2),torch.zeros(2,136),torch.from_numpy(tags[:2]))
        self.assertTrue(torch.isfinite(z).all())
