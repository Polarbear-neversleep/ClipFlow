import unittest
import numpy as np
import torch
from experiments.kr1k.p3i_data import masks
from experiments.kr1k.p3i import compact,Gated,HyFormer,D


class InterferenceTests(unittest.TestCase):
    def test_exposure(self):
        ids=np.zeros((1,320),int)
        ids[0,[0,1,200,201,202,300,301]]=[1,2,1,3,4,3,5]
        video=ids.copy()
        video[0,202]=2
        age=ids.copy()
        f=masks(ids,video,age)
        self.assertEqual(f[0,200].tolist(),[True,True,False])
        self.assertEqual(f[0,201].tolist(),[True,True,True])
        self.assertEqual(f[0,202].tolist(),[False,True,True])
        self.assertFalse(f[0,300,0])
        h=np.stack([ids,ids],-1)
        for k,rand in [('dedup','rand_dup'),('align','rand_time'),('both','rand_both')]:
            x=compact(h,age,f,k,42)
            r=compact(h,age,f,rand,42)
            np.testing.assert_array_equal(x[:,:200],r[:,:200])
            np.testing.assert_array_equal(x[:,:,2]>0,r[:,:,2]>0)
        self.assertEqual(compact(h,age,f,'dedup',42)[0,200,0],4)

    def test_gating(self):
        fields=torch.randn(2,3,4,D)
        means=[torch.randn(2,D) for _ in range(3)]
        for kind in ('candidate','user','half'):
            m=Gated(kind)
            fields[:,:,0]=fields[:,:1,0].clone()
            g=m.behavior_gate(fields,means)
            torch.testing.assert_close(g,torch.full_like(g,.5))
            if kind!='half':
                torch.nn.init.normal_(m.net[-1].weight)
                g=m.behavior_gate(fields,means)
                self.assertEqual(torch.allclose(g[:,0],g[:,1]),kind=='user')
        torch.manual_seed(42)
        ref=HyFormer()
        torch.manual_seed(42)
        other=Gated('candidate')
        for k,v in ref.state_dict().items():
            torch.testing.assert_close(v,other.state_dict()[k])
