import unittest
import numpy as np
import torch
from experiments.kr1k.p3j import EventFormer,HyFormer,permute_codes
from experiments.kr1k.p3j_data import merge_rows


class TokenTests(unittest.TestCase):
    def test_rows(self):
        ids=np.zeros((2,320),int)
        ids[0,[0,1,200,201,300]]=[4,2,4,3,4]
        seq=np.ones((2,320,3),int)
        merged,aligned=merge_rows(ids,seq)
        self.assertEqual(merged[0,:4,3].tolist(),[7,2,1,0])
        self.assertEqual(aligned[0,:2].tolist(),[7,1])
        self.assertFalse(merged[1].any())
        x=merged[:,:,[0,1,3]]
        permute_codes(x,12)
        np.testing.assert_array_equal(np.sort(x[:,:,2],1),np.sort(merged[:,:,3],1))
        np.testing.assert_array_equal(x[:,:,2]>0,merged[:,:,3]>0)

    def test_initial_control(self):
        torch.manual_seed(42)
        ref=HyFormer('single')
        torch.manual_seed(42)
        model=EventFormer('long_bits')
        h=torch.ones(2,320,3,dtype=torch.int32)
        h[1]=0
        h[0,0,2]=7
        u=torch.arange(2)
        i=torch.ones(2,3,2,dtype=torch.long)
        x=torch.randn(2,3,12)
        t=h[:,:,0]
        y=model(u,i,h,x,t)
        torch.testing.assert_close(y,ref(u,i,h[:,:,:2],x,t))
        y.sum().backward()
        self.assertTrue(model.feedback.weight.grad.abs().sum()>0)

    def test_masked_codes(self):
        for arm,omit in [('no_like',4),('no_click',2)]:
            codes=EventFormer(arm).codes
            torch.testing.assert_close(codes[7],codes[7-omit])
        self.assertEqual(EventFormer('joint').codes.unique(dim=0).size(0),8)

    def test_shuffle_cache(self):
        from experiments.kr1k.p3j import history_key,ARMS
        for arm in ARMS:
            self.assertEqual(history_key(arm)=='shuffle','shuffle' in arm)
        self.assertNotEqual(history_key('bits'),history_key('long_bits'))
