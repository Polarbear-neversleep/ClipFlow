import unittest

import numpy as np
import torch
from clipflow.retrieval.gate import standard,choose,fit_gate,FIT,TUNE,TEST,GRID,utility
from clipflow.retrieval.popular import WINDOWS

class FusionTests(unittest.TestCase):
    def test_split(self):
        self.assertLess(max(FIT),min(TUNE))
        self.assertLess(max(TUNE),min(TEST))
        self.assertFalse(set(TEST)&set().union(*WINDOWS.values()))

    def test_mask_normalization(self):
        valid=torch.tensor([[True,True,False],[True,True,True]])
        a=torch.tensor([[1.,3.,-999.],[1.,2.,5.]])
        b=torch.tensor([[3.,2.,42.],[7.,1.,6.]])
        p,sp=standard(a,valid)
        t,st=standard(b,valid)
        self.assertEqual(p[0].tolist(),[-1.,1.,0.])
        torch.testing.assert_close(((p+.5*t)*sp)[valid],((a+.5*sp/st*b)-((a+.5*sp/st*b)*valid).sum(1,keepdim=True)/valid.sum(1,keepdim=True))[valid])
        self.assertTrue(torch.isfinite(standard(a*0,valid)[0]).all())

    def test_adaptive(self):
        x=np.array([[-1.,0],[1.,0]]*5)
        y=np.zeros((len(x),len(GRID)))
        y[x[:,0]<0,2]=3
        y[x[:,0]>0,5]=3
        g=fit_gate(x,y,.1)
        np.testing.assert_array_equal(choose(x[:2],g),[2,5])
        self.assertAlmostEqual(utility(np.array([.02,.005,.04])),1.)
