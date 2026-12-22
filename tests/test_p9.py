import unittest
import numpy as np
from experiments.kr27k.p9_history import DAYS,unique_targets,member
from clipflow.evaluation.audit import partition,stage

class Audit(unittest.TestCase):
    def test_cutoff_and_dedup(self):
        self.assertEqual(DAYS,tuple(range(19113,19117)))
        k,t,n=unique_targets(np.zeros(4,dtype=np.int64),np.array([3,3,3,5]),np.array([20,15,10,5]),np.array([1,1,0,1]))
        self.assertEqual(n,3)
        np.testing.assert_array_equal(k,[3,5])
        np.testing.assert_array_equal(t,[15,5])
        self.assertFalse(member(k,np.array([])).any())

    def test_partition(self):
        ix=np.arange(8)
        masks=partition(ix>=1,ix>=2,ix>=3,ix==3,ix>=5,ix>=6,ix>=7)
        np.testing.assert_array_equal(np.stack(list(masks.values())),np.eye(8))
        with self.assertRaises(AssertionError):
            partition(ix>=1,ix>=2,ix>=3,ix==5,ix>=5,ix>=6,ix>=7)

    def test_caps(self):
        a=stage(np.array([0,1,12]),np.array([1,1,20]))
        self.assertEqual(a['cap10'],11)
        self.assertAlmostEqual(a['oracle_r'],.5)
        self.assertAlmostEqual(a['oracle_n'],2/3)
        self.assertAlmostEqual(a['recall'],1.6/3)
