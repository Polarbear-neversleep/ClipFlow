import unittest
import numpy as np
import torch
from experiments.kr1k.p3_models import Ranker, Activation, list_loss
from experiments.kr1k.p3_eval import metrics
from experiments.kr1k.p3_train import MODES


class TestP3(unittest.TestCase):
    def test_attention_equivalence(self):
        m=Activation(8)
        x=torch.randn(2,4,8)
        h=torch.randn(2,50,8)
        mask=torch.rand(2,50)>.3
        a=x[:,:,None].expand(-1,-1,50,-1)
        b=h[:,None].expand(-1,4,-1,-1)
        expected=(m.v(m.w(torch.cat([a,b,a-b,a*b],-1))).squeeze(-1)*mask[:,None])@h
        torch.testing.assert_close(m(x,h,mask),expected)

    def test_no_cross_candidate_leak(self):
        torch.manual_seed(42)
        u=torch.tensor([0,1])
        v=torch.randint(1,8,(2,5,2))
        hist=torch.randint(1,8,(2,50,2))
        hist[0]=0
        x=torch.randn(2,5,15)
        for mode in MODES:
            m=Ranker(mode,15).eval()
            y=m(u,v,hist,x)
            torch.testing.assert_close(y[:,:1],m(u,v[:,:1],hist,x[:,:1]))
            self.assertTrue(torch.isfinite(y).all())
            loss=list_loss(y,torch.randint(0,2,y.shape).float(),True)
            loss.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))

    def test_empty_labels(self):
        z=torch.randn(2,10,3,requires_grad=True)
        loss=list_loss(z,torch.zeros_like(z),True)
        loss.backward()
        self.assertEqual(loss.item(),0.)
        self.assertEqual(z.grad.abs().sum().item(),0.)

    def test_new_to_ten(self):
        y=np.zeros((1,100))
        y[0,[0,90]]=1
        new=y.astype(bool)
        a=metrics(np.arange(100)[None,:],y,new,np.array([4]))
        np.testing.assert_allclose(a[0,[0,2,3,4,5]],[.25,1,1,1,2])
        self.assertLess(a[0,1],.5)
