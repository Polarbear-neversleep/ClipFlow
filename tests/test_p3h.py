import unittest
import torch
from clipflow.ranking.fine.hyformer import mix,HyFormer
from experiments.kr1k.p3h import model,ABLATE,LENGTHS


class TestHy(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.u=torch.tensor([1,2])
        self.i=torch.randint(1,9,(2,4,2))
        self.h=torch.randint(1,9,(2,sum(LENGTHS),2))
        self.h[0]=0
        self.h[1,310:]=0
        self.x=torch.randn(2,4,12)
        self.t=torch.arange(sum(LENGTHS)).repeat(2,1)

    def test_mix(self):
        x=torch.arange(12).view(1,3,4)[:,:,:3]
        torch.testing.assert_close(mix(x),x.transpose(-1,-2))

    def test_isolation(self):
        for k in ('hy','din','long'):
            m=model(k,'best')
            z=m(self.u,self.i,self.h,self.x,self.t)
            self.assertTrue(torch.isfinite(z).all())
            age=self.t.clone()
            age[self.h[...,0]==0]=999
            subset=m(self.u,self.i[:,[1,3]],self.h,self.x[:,[1,3]],age)
            torch.testing.assert_close(z[:,[1,3]],subset,atol=1e-5,rtol=1e-5)
            z.sum().backward()
            for n,p in m.named_parameters():
                self.assertIsNotNone(p.grad,n)
                self.assertTrue(torch.isfinite(p.grad).all(),n)

    def test_single(self):
        changed=self.h.clone()
        changed[:,200:]=1
        for k in ('hy','din','long'):
            m=model(k,'single')
            f=lambda h:m(self.u,self.i,h,self.x,self.t)
            torch.testing.assert_close(f(self.h),f(changed))
            m.mode='best'
            self.assertGreater((f(self.h)-f(changed)).abs().max().item(),1e-6)

    def test_ablations(self):
        for mode in ABLATE:
            m=HyFormer(mode)
            self.assertTrue(torch.isfinite(m(self.u,self.i,self.h,self.x,self.t)).all())
