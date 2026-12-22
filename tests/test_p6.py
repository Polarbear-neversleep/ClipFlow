import unittest
from unittest.mock import patch
import numpy as np
import torch
from clipflow.ranking.fine.selection import ARMS,KINDS,GRID,STRUCT,TR,VA,HOLD,rate,make,adapt,h
from experiments.kr27k.p6_eval import choose

class MultiDay(unittest.TestCase):
    def test_protocol(self):
        self.assertTrue(max(TR)<min(VA)<max(VA)<min(HOLD))
        self.assertEqual(len(VA),3)
        self.assertEqual(len(set(ARMS)),34)
        for k in KINDS:
            self.assertEqual({a for key,a in ARMS if key==k and a not in STRUCT},set(GRID))
        curves=np.zeros((2,3,3,3))
        curves[:,0,2,2]=1
        curves[:,1,:,2]=.4
        curves[:,2,:,2]=.4
        self.assertEqual(choose(curves)[0],1)
    def test_rates(self):
        for a in ('cos','warm'):
            rates=[rate(a,j,100) for j in range(100)]
            self.assertAlmostEqual(rates[-1],.0001)
            self.assertAlmostEqual(max(rates),.001)
        self.assertLess(rate('warm',0,100),rate('cos',0,100))
    def test_structure(self):
        torch.set_num_threads(1)
        inputs=[torch.arange(2),torch.ones(2,4,2,dtype=torch.int),torch.ones(2,200,2,dtype=torch.int),
                torch.randn(2,4,23),torch.arange(200).repeat(2,1),torch.ones(2,4)]
        inputs[2][0]=0
        with patch.object(torch.nn.Module,'cuda',lambda m:m),torch.no_grad():
            for a in ['slow50',*STRUCT]:
                torch.manual_seed(42)
                m=make('hy',a).eval()
                u,i,his,x,t,y=adapt(inputs,'hy',a)
                z=m(u,i,his,x,t)
                self.assertTrue(torch.isfinite(z).all())
                torch.testing.assert_close(m(u,i.flip(1),his,x.flip(1),t),z.flip(1))
                self.assertEqual(h.D,40)
                if a=='no_time':self.assertFalse(t.any())
                if a=='pool_only':
                    q=torch.ones((2,4,2,40))
                    self.assertFalse(m.layers[0].decode(his,q,his[:,:,0]>0)[1][0].any())
    def test_schedule_independent_init(self):
        with patch.object(torch.nn.Module,'cuda',lambda m:m):
            for k in KINDS:
                torch.manual_seed(42)
                a=make(k,'fast50')
                torch.manual_seed(42)
                b=make(k,'slow200')
                torch.testing.assert_close(a.state_dict(),b.state_dict(),rtol=0,atol=0)
