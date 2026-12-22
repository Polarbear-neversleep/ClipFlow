import unittest
from unittest.mock import patch
import torch
from clipflow.ranking.fine.lightweight import ARMS,aux_loss,build
from experiments.kr27k.p7_eval import contrast
from experiments.kr27k.p7_cost import removed_macs

class P7(unittest.TestCase):
    def test_aux(self):
        a=torch.randn(4,8,requires_grad=True)
        b=torch.zeros_like(a)
        z=aux_loss(a,b)
        self.assertEqual(z.item(),0.)
        z.backward()
        self.assertFalse(a.grad.any())
        b[1,2]=1
        torch.testing.assert_close(aux_loss(a,b),-a[1].log_softmax(0)[2])
    def test_controls(self):
        self.assertEqual(len(ARMS),8)
        torch.set_num_threads(1)
        with patch.object(torch.nn.Module,'cuda',lambda x:x):
            for n in ('100','200'):
                base=build('full'+n,42).state_dict()
                for k in ('full','lite'):
                    model=build(k+'like'+n,42)
                    for key,x in model.state_dict().items():
                        if key.startswith('like.'):continue
                        torch.testing.assert_close(base[key],x,atol=0,rtol=0)
                    if k=='lite':
                        self.assertFalse(any('.encoder.' in key for key in model.state_dict()))
                    del model.like
                    torch.testing.assert_close(model.state_dict(),build(k+n,42).state_dict())
    def test_contrast(self):
        c=contrast(dict(full100=2,lite100=4,fulllike100=5,litelike100=7),100)
        self.assertEqual(c['interaction'],0)
        self.assertEqual(c['like_on_lite'],3)
        self.assertGreater(removed_macs(200),removed_macs(100))
