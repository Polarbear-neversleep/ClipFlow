"""Run on Linux with the compiled kernels. No dataset needed."""
import unittest
import numpy as np
from clipflow.retrieval.sparse import retrieve
from clipflow.retrieval.compare import score


class Check(unittest.TestCase):
    def test_item_and_transition(self):
        # Repeated view of 0, ties at timestamp 1 and a gap > 30 minutes.
        v=[0,0,0,2,3,0,4,5,6]
        t=[1,2,1,1,3,1,2,3,1800004]
        off=[0,2,5,9]
        c,r=retrieve(3,10,off,v,t,off,v)
        self.assertEqual(c[0,:6].tolist(),[2,3,4,5,6,-1])
        self.assertEqual(r[0,:4].tolist(),[4,3,5,-1])
        self.assertNotIn(2,r[0])
        self.assertNotIn(6,r[0])
        a,b=retrieve(3,10,off,v,t,[0,3,6,10],[0,0,4]+v[2:])
        self.assertNotIn(4,a[0])
        self.assertNotIn(4,b[0])

    def test_binary_similarity(self):
        rng=np.random.default_rng(31)
        h=rng.integers(25,size=(12,9))
        off=np.arange(13)*9
        c,_=retrieve(12,25,off,h.ravel(),np.arange(h.size),off,h.ravel())
        x=np.zeros((12,25))
        x[np.arange(12)[:,None],h]=1.
        z=x/np.sqrt(x.sum(0).clip(1))
        mat=(x@z.T)
        np.fill_diagonal(mat,0)
        sim=(mat@z)*(x==0)
        for j,a in enumerate(c):
            scores=sim[j,a[a>=0]]
            np.testing.assert_allclose(scores,np.sort(sim[j,sim[j]>0])[::-1],atol=1e-5)

    def test_metrics(self):
        base=np.arange(100)[None,:]
        extra=100+base
        truth=[0,90,100,101]
        a=score([base,extra],[0,4],truth,1,10)[0]
        np.testing.assert_allclose(a[[0,1,3,4,5,6,7,9]],[1,.25,4,2,1,0,0,100])
        b=score([base,extra],[0,4],truth,2)[0]
        np.testing.assert_allclose(b[[0,1,3,4,5,6,7,9]],[.75,.75,3,2,3,2,2,100])
        a=score([base,base],[0,4],truth,1,10)[0]
        self.assertEqual(a[4],0)
        self.assertEqual(a[9],100)


    def test_head_and_tail(self):
        base=np.arange(100)[None,:]
        hot=base+1
        other=base+101
        truth=[0,1,90,100,101]
        a=score([base,hot], [0,5],truth,3)
        b=score([base,hot,other],[0,5],truth,5,0)
        np.testing.assert_equal(a,b)
        c=score([base,hot,other],[0,5],truth,5,5)
        self.assertEqual(c[0,9],100)
        self.assertEqual(a[0,2],c[0,2])
        self.assertEqual(c[0,4],2)


if __name__=='__main__':
    unittest.main()
