import unittest
import numpy as np
from clipflow.ranking.coarse.candidates import union,ranks,K,D
from clipflow.ranking.coarse.screen import select,take

class CoarseTest(unittest.TestCase):
    def test_padding_and_route_rank(self):
        x=np.tile(np.arange(100),(2,1))
        y=x.copy()
        y[0,:3]=[201,-1,200]
        y[1,0]=250
        p=union([x,y,x,y])
        np.testing.assert_array_equal(p[:,:100],x)
        np.testing.assert_array_equal(p[:,100:103],[[201,200,-1],[250,-1,-1]])
        r=ranks(p,[x,y])
        np.testing.assert_array_equal(r[:,100:103,1],[[1,3,101],[1,101,101]])
        self.assertTrue((r[p<0]==101).all())

    def test_ties_and_protection(self):
        z=np.zeros((2,K))
        z[:,200:]=-np.inf
        z[1,100:200]=1.
        expected=np.arange(100)
        pick=select(z,50)
        np.testing.assert_array_equal(pick[0],expected)
        np.testing.assert_array_equal(pick[1],np.r_[0:50,100:150])
        self.assertTrue(np.isfinite(take(z,pick)).all())
        np.testing.assert_array_equal(select(z,0)[1],expected+100)
        self.assertEqual(max(D),19116)
