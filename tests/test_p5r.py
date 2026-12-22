import unittest
import numpy as np
import torch
from clipflow.ranking.fine.hybrid import Hybrid,loss
from experiments.kr27k.p5r_eval import protect,measure
from experiments.kr27k.p5r_extra import merge,push,LENS
from clipflow.data.partition import N

class Revival(unittest.TestCase):
    def test_streams(self):
        a=np.zeros((1,sum(LENS),3),np.int64)
        a[0,:2]=[[7,90,8],[7,80,5]]
        a[0,50:52]=[[3,110,9],[7,90,8]]
        a[0,75]=[7,90,8]
        merged,bits=merge(a)
        self.assertEqual(merged[0,:3,2].tolist(),[9,8,5])
        self.assertEqual(bits[0,:4].tolist(),[2,7,1,0])
        self.assertFalse(merged[0,3:].any())
    def test_roll(self):
        old=np.zeros((N,2,3),np.int64)
        old[0,0]=[10,1,1]
        ev=tuple(map(np.array,[[0,1,1],[9,3,4],[2,2,2],[2,3,4]]))
        updated=push(old,ev,np.arange(3),2)
        self.assertEqual(updated[:2,:,0].tolist(),[[9,10],[4,3]])
    def test_equal(self):
        z=torch.randn(3,100)
        y=torch.zeros_like(z)
        y[:,2]=1
        torch.testing.assert_close(loss(z,y,'base'),loss(torch.stack([z,z,z],2),torch.stack([y,y*0,y*0],2),'dual'))
    def test_hybrid(self):
        torch.set_num_threads(1)
        for a in ('base','multi','bits'):
            m=Hybrid(50,a).eval()
            n=sum(m.lengths)
            h=torch.ones((2,n,3),dtype=torch.long)
            h[0]=0
            u=torch.arange(2)
            x=torch.randn(2,3,23)
            i=torch.ones((2,3,2),dtype=torch.long)
            t=h[:,:,0]
            with torch.no_grad():
                z=m(u,i,h,x,t)
                self.assertTrue(torch.isfinite(z).all())
                torch.testing.assert_close(z.flip(1),m(u,i.flip(1),h,x.flip(1),t))
    def test_leader(self):
        a=np.array([[1.,5.,2.,3.]])
        b=np.array([[4.,1.,8.,3.]])
        self.assertEqual(np.argsort(-protect(a,b)).tolist(),[[1,2,0,3]])
