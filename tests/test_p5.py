import unittest
import numpy as np
from clipflow.ranking.fine.baseline import metrics,DISCOUNT
from clipflow.data.slates import TRAIN,VAL,HOLD,TUNE,contains
from experiments.kr27k.p5_eval import stats

class FrozenRanking(unittest.TestCase):
    def test_dates(self):
        self.assertTrue(max(TUNE)<min(TRAIN) and max(TRAIN)<min(VAL)
                        and max(VAL)<min(HOLD) and max(HOLD)<=19116)

    def test_credit(self):
        y=np.zeros((2,100),bool)
        y[0,[1,55,99]]=True
        route=np.zeros(y.shape,np.int8)
        route[0,55]=2
        route[0,99]=5
        order=np.tile(np.arange(100),(2,1))
        order[0,[1,55,2,99]]=[55,1,99,2]
        z=stats(y,route,order)
        self.assertEqual(z['tag'],[1,1,0,0,1])
        self.assertEqual(z['both'],[1,0,1,1,0])
        self.assertEqual(z['tower_new'],[1,0,1,1,0])
        m=metrics(y,np.array([12,5]),order)
        np.testing.assert_allclose(m[0],[3/12,2/12,DISCOUNT[1:3].sum()/DISCOUNT.sum()])
        np.testing.assert_array_equal(m[1],[0,0,0])

    def test_identity(self):
        np.testing.assert_array_equal(contains(np.array([2,10,14,30]),np.array([10,10,2])),[1,1,0,0])
