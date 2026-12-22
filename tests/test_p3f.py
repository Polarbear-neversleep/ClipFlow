import unittest
import torch
import numpy as np
from experiments.kr1k.p3f_source import make, route
from experiments.kr1k.p3e import Rank, WIDTH


class SourceTest(unittest.TestCase):
    def test_route_is_list_local(self):
        new=route(np.array([[2,3],[3,4]]),np.array([[2,4],[3,2]]))
        np.testing.assert_array_equal(new,[[False,True],[False,True]])

    def test_identity_and_gradients(self):
        torch.manual_seed(1)
        u=torch.arange(2)
        items=torch.randint(1,8,(2,4,2))
        h=torch.randint(1,8,(2,200,2))
        t=torch.arange(1,201).repeat(2,1)
        x=torch.randn(2,4,12)
        flags=torch.tensor([[0.,1,0,1],[1.,0,1,0]])
        for k in WIDTH:
            torch.manual_seed(42)
            ref=Rank(k,WIDTH[k],4,2)(u,items,h,x,t)
            for mode in ('cross','flag','shuffle'):
                torch.manual_seed(42)
                model=make(k,mode)
                z=model(u,items,h,torch.cat([x,flags.unsqueeze(-1)],-1),t)
                torch.testing.assert_close(ref,z)
                z.sum().backward()
                self.assertTrue(model.context.delta.grad.abs().sum()>0)
                with torch.no_grad():
                    model.context.delta.normal_()
                    other=model(u,items,h,torch.cat([x,flags.unsqueeze(-1)],-1),t)
                torch.testing.assert_close(other[flags==0],ref[flags==0])
                self.assertGreater((other-ref).abs().max().item(),1e-6)
