import unittest
import numpy as np
import torch
from experiments.kr27k.p11 import FIT,VA,HOLD,prior,features,model,prepare,FAMILIES,ROUTE_ARMS
from experiments.kr27k.p11_oof import pack
from experiments.kr27k.p11_eval import blend

class Alignment(unittest.TestCase):
    def test_blend_is_within_user(self):
        a=np.array([[1.,3.,2.],[1.,1.,1.]])
        b=np.array([[3.,1.,2.],[1.,3.,2.]])
        z=blend(a,b)
        self.assertTrue(np.isfinite(z).all())
        np.testing.assert_allclose(z[0],0,atol=1e-7)
        np.testing.assert_allclose(z,blend(a*5+7,b*10-4),atol=1e-7)
        self.assertEqual(z[1].argmax(),1)

    def test_crossfit(self):
        self.assertEqual(FIT,list(range(19106,19110)))
        for d in FIT+VA+HOLD:
            self.assertLess(max(prior(d)),d)
            self.assertEqual(prior(d),list(range(19105,min(d,19110))))
        with self.assertRaises(AssertionError):prior(19118)

    def test_inputs(self):
        z=np.arange(310,dtype='f')[None]
        z[:,300:]=-np.inf
        i,f=pack(z,'tree')
        np.testing.assert_array_equal(i[0],np.r_[0:50,250:300])
        np.testing.assert_array_equal(f[0,:,1],300-i[0])
        self.assertTrue(np.isfinite(f).all())
        np.testing.assert_array_equal(pack(z,'dcn')[0][0],np.arange(200,300))
        x=np.ones((1,100,23),'f')
        r=np.ones((1,100,7),'B')
        for arm,n in [('align',23),('old',23),('score',31),('lite',33)]+[(k,30) for k in ROUTE_ARMS]:
            v=features(x,r,f,arm)
            self.assertEqual(v.shape,(1,100,34))
            self.assertTrue((v[...,n:33]==0).all())
            if arm not in ('old','align'):np.testing.assert_array_equal(v[...,33],i>=100)
        self.assertTrue((f[0,:,1]>0).all())

    def test_backbones(self):
        x=torch.ones(2,4,34)
        data=[torch.arange(2),torch.ones(2,4,2,dtype=torch.long),torch.ones(2,200,2,dtype=torch.long),x,torch.ones(2,200),torch.ones(2,4)]
        data[2][1]=0
        with torch.no_grad():
            for a,b in zip(FAMILIES,ROUTE_ARMS):
                m=model(a,42)
                other=model(b,42)
                for t,v in zip(m.parameters(),other.parameters()):self.assertTrue(torch.equal(t,v))
                z=m(*prepare(data,b)[:-1])
                self.assertEqual(z.shape,(2,4))
                self.assertTrue(torch.isfinite(z).all())
