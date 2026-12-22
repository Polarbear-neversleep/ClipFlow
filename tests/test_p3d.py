import unittest

import torch
from experiments.kr1k.p3d import dates, loss, Ranker, TRAIN
from experiments.kr1k.p3d_joint import Joint
from experiments.kr1k.p3_models import list_loss
from experiments.kr1k.p3d_exposure import pair


class TestP3d(unittest.TestCase):
    def test_only_exposed_negatives(self):
        z=torch.tensor([[1.,9.,2.,3.],[1.,2.,3.,4.],[2.,3.,1.,4.]],requires_grad=True)
        y=torch.tensor([[1.,0.,0.,0.],[1.,0.,0.,0.],[0.,0.,0.,0.]])
        mask=torch.tensor([[0,0,1,1],[0,0,0,0],[0,1,1,1]],dtype=torch.bool)
        v=pair(z,y,mask,True)
        torch.testing.assert_close(v,torch.nn.functional.softplus(torch.tensor(2.)))
        v.backward()
        self.assertEqual(z.grad[0,1],0)
        self.assertEqual(z.grad[1:].abs().sum(),0)

    def test_windows(self):
        for w in TRAIN:
            self.assertEqual(dates(w,4),TRAIN[w])
            self.assertEqual(dates(w,14)[-7:],dates(w,7))
            self.assertEqual(len(set(dates(w,14))),14)
        self.assertEqual(dates('april',14)[0],20220412)

    def test_objective(self):
        y=torch.randint(2,(4,20,3)).float()
        y[0]=0
        z=torch.randn_like(y)
        torch.testing.assert_close(list_loss(z,y,False),loss(z[:,:,0],y[:,:,0]))

    def test_initial_and_isolation(self):
        u=torch.arange(3)
        i=torch.randint(1,8,(3,7,2))
        h=torch.randint(1,8,(3,50,2))
        h[0]=0
        x=torch.randn(3,7,12)
        t=torch.arange(50).repeat(3,1)
        torch.manual_seed(42)
        ref=Ranker('no_prior',15)(u,i,h,torch.nn.functional.pad(x,(3,0)))[:,:,0]
        for mode in ('fixed','gate','blind','age'):
            torch.manual_seed(42)
            model=Joint(mode)
            z=model(u,i,h,x,t)
            torch.testing.assert_close(ref,z)
            z.sum().backward()
            self.assertTrue(model.project.weight.grad.abs().sum()>0)
            torch.nn.init.normal_(model.project.weight,std=.05)
            pred=model(u,i,h,x,t)
            torch.testing.assert_close(pred[:,:2],model(u,i[:,:2],h,x[:,:2],t))
            if mode=='blind':
                _,_,g=model(u,i,h,x,t,True)
                self.assertTrue(torch.isfinite(g).all())
