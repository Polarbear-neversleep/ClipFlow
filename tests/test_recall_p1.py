import unittest
import numpy as np
import pandas as pd
from experiments.kr1k.recall_p1 import midnight, partition, merge, popular, compare, intervals, BASE


class RetrievalTest(unittest.TestCase):
    def test_wrong_date_and_midnight(self):
        t = midnight(20220504)
        df = pd.DataFrame({"date":[20220504,20220504,20220505,20220505],
                           "time_ms":[t-1,t,t+86399999,t+86400000]})
        past, now = partition(df, 20220504, "timestamp")
        self.assertEqual(past.index.tolist(), [0])
        self.assertEqual(now.index.tolist(), [1,2])
        with self.assertRaises(ValueError):
            partition(df, 20220505,"timestamp")

    def test_tie_break_and_discount(self):
        ids, _ = popular(np.array([5,2,5,2]))
        self.assertEqual(ids.tolist(), [2,5])
        ids, _ = popular(np.array([5,2,5,2]),np.array([1,.2,.3,.2]))
        self.assertEqual(ids.tolist(), [5,2])

    def test_budget_and_denominator(self):
        pool = merge(np.arange(120), [2,110,110,130])
        self.assertEqual(len(pool),100)
        self.assertEqual(pool[:90],list(range(90)))
        self.assertEqual(compare({1,130,999},pool,{1}, {1,130},130)[2:],[1,0,1.,1.])

    def test_user_paired_intervals(self):
        d = {BASE:{0:[0.,0.],1:[.5,.5]}, "new":{0:[.2,.3],1:[.7,.8]}}
        bounds = intervals([d,d])["new"]
        np.testing.assert_allclose(bounds["r100"],[.2,.2])
        np.testing.assert_allclose(bounds["n10"],[.3,.3])
