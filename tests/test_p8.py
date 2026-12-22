import unittest
from unittest.mock import patch
import torch
from experiments.kr27k.p8 import TimeBias,objective,model,GROUPS
from experiments.kr27k.p8_task import TASKS
from clipflow.inference.cache import Fast

class TestP8(unittest.TestCase):
    def test_time(self):
        t=torch.tensor([[0,7200,86400],[0,0,0]])
        for a in ['relative','bucket']:
            m=TimeBias(a)
            b=m(t,t>0)
            self.assertTrue(torch.isfinite(b).all())
            self.assertFalse(b.any())
        self.assertAlmostEqual(TimeBias('fixed')(t,t>0)[0,0,0,2].exp().item(),.5,places=6)

    def test_pair(self):
        y=torch.tensor([[1.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.]])
        for mode in GROUPS['loss']:
            z=torch.zeros_like(y,requires_grad=True)
            objective(z,y,mode).backward()
            self.assertLess(z.grad[0,0],0)
            self.assertTrue(torch.isfinite(z.grad).all())
            self.assertGreater(objective(-y,y,mode),objective(y,y,mode))

    def test_controls(self):
        torch.set_num_threads(1)
        x=(torch.arange(2),torch.ones(2,4,2,dtype=torch.long),torch.ones(2,202,2,dtype=torch.long),
           torch.randn(2,4,23),torch.arange(202).repeat(2,1))
        x[2][0]=0
        x[2][:,-2:]=0
        with patch.object(torch.nn.Module,'cuda',lambda m:m):
            z=model(dict(time='off'),42)(*x)
            for t in ['bucket','relative']:
                m=model(dict(time=t),42)
                out=m(*x)
                torch.testing.assert_close(z,out)
                out.sum().backward()
                self.assertTrue(torch.isfinite(m.time_bias.table.grad).all())
            for a in [*GROUPS['source'],*TASKS]:
                cfg={'time':'off','task' if a in TASKS else 'source':a}
                m=model(cfg,42)
                q=m(*x)
                if a in TASKS:
                    q,b=q
                    self.assertTrue(torch.isfinite(b).all())
                torch.testing.assert_close(z,q)
                q.sum().backward()
                torch.testing.assert_close(q,m.eval()(*x))
                torch.testing.assert_close(q,Fast(m)(*x),atol=1e-5,rtol=1e-5)
            for mode in ('off','fixed','bucket','relative'):
                m=model(dict(time=mode),42).eval()
                if hasattr(m,'time_bias') and hasattr(m.time_bias,'table'):
                    torch.nn.init.normal_(m.time_bias.table,std=.03)
                torch.testing.assert_close(m(*x),Fast(m)(*x),atol=1e-5,rtol=1e-5)
