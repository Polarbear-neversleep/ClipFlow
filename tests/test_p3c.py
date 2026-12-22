import unittest
import torch
from clipflow.ranking.fine.rankers import Rank
from experiments.kr1k.p3c import KINDS,GRID


class TestP3c(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.u=torch.arange(3)
        self.x=torch.randn(3,5,12)
        self.i=torch.randint(1,9,(3,5,2))
        self.h=torch.randint(1,9,(3,10,2))
        self.h[0]=0
        self.h[1,3:]=0
        self.age=torch.arange(1,11).repeat(3,1)*(self.h[:,:,0]>0)

    def test_candidate_isolation_and_padding(self):
        for kind in KINDS:
            with self.subTest(kind=kind):
                m=Rank(kind,32,4,4,2 if kind=='long' else 1)
                z=m(self.u,self.i,self.h,self.x,self.age)
                self.assertTrue(torch.isfinite(z).all())
                z.sum().backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))
                age=self.age.clone()
                age[age==0]=999
                ix=[3,0]
                subset=m(self.u,self.i[:,ix],self.h,self.x[:,ix],age)
                torch.testing.assert_close(z[:,ix],subset,atol=1e-5,rtol=1e-5)

    def test_capacity_and_grid(self):
        sizes=[]
        for k,d in KINDS.items():
            sizes.append(sum(p.numel() for p in Rank(k,d,4,2).parameters()))
        # Each fixed arm within 6% of the 160k target.
        self.assertTrue(all(abs(n/160000-1)<.06 for n in sizes))
        for d,heads,layers,n,lr,timed,merge in GRID:
            self.assertEqual(d%heads,0)
            self.assertEqual(n%merge,0)
            self.assertLessEqual(n,200)

    def test_history_changes_scores(self):
        for k in KINDS:
            m=Rank(k,32,4,2)
            z=m(self.u,self.i,self.h,self.x,self.age)
            other=m(self.u,self.i,self.h,self.x,self.age*1000)
            torch.testing.assert_close(z[0],other[0])
            self.assertGreater((z[2]-other[2]).abs().max().item(),1e-7)
