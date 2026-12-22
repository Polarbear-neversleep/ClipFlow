import unittest
import torch
from experiments.kr1k.p3g import objective, weights, ARMS


class TestLoss(unittest.TestCase):
    def test_positions(self):
        z=torch.arange(12.,0.,-1).view(1,-1)
        y=torch.zeros_like(z)
        y[0,10]=1
        w=weights(z,y,'lambda')
        self.assertEqual(w.count_nonzero(),10)
        torch.testing.assert_close(w[0,10,9],1/torch.log2(torch.tensor(11.)))
        self.assertEqual(w[0,10,0],1)
        self.assertEqual(weights(z,y,'boundary').sum(),10)
        self.assertEqual(weights(z,y,'ranknet').sum(),11)

    def test_edge(self):
        for mode in ARMS:
            z=torch.zeros(2,12,requires_grad=True)
            empty=objective(z,torch.zeros_like(z),mode)
            self.assertEqual(float(empty),0.)
            y=torch.zeros_like(z)
            y[1,10]=1
            v=objective(z,y,mode)
            v.backward()
            self.assertTrue(torch.isfinite(z.grad).all())
            self.assertLess(z.grad[1,10],0)
            self.assertGreater(z.grad[1,9],0)
            self.assertEqual(z.grad[0].abs().sum(),0)

    def test_within_top(self):
        z=torch.arange(12.,0.,-1).view(1,-1)
        y=torch.zeros_like(z)
        y[0,1]=1
        self.assertGreater(weights(z,y,'lambda')[0,1,0],0)
        self.assertEqual(weights(z,y,'boundary')[0,1,0],0)
        self.assertEqual(weights(z,y,'boundary')[0,1,11],1)
