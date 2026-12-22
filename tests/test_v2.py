import unittest
import pandas as pd
import numpy as np
import torch

from clipflow.retrieval.tower_variants import dynamic, negatives, history_tags, Variant, MODES, MS, midnight


class TestV2(unittest.TestCase):
    def test_clock(self):
        t = midnight(20220502)
        df = pd.DataFrame({"video_id":[1,1,1,1,1],"time_ms":[t-MS-1,t-MS,t-1,t,t+1],
                           "long_view":[1,0,1,1,1]})
        dates = np.array([0,midnight(20220501)//MS+1])
        d = dynamic(df,t,dates)
        np.testing.assert_allclose(d[1],[np.log(2),np.log(3),np.log(2),np.log(2),np.log(2)/6,1])
        np.testing.assert_array_equal(d[0],np.zeros(6))

    def test_negative_selection(self):
        data = pd.DataFrame({"user_id":[0,0,0,0,1],"video_id":[1,1,2,3,4],"long_view":[0,1,0,0,1]})
        n = negatives(data,data.iloc[[1]*100+[4]],np.arange(5),42)
        self.assertTrue(np.isin(n[:-1],[2,3]).all())
        self.assertTrue((n[:-1,1]>=n[:-1,0]).all())
        self.assertTrue((n[-1]==-1).all())

    def test_history(self):
        h = history_tags(pd.DataFrame({"user_id":[0,0],"video_id":[1,2]}),np.arange(3)[:,None])
        self.assertEqual(h[0,:3].tolist(),[3,2,0])
        for mode in MODES+("time_attention",):
            model = Variant(mode)
            q = model.encode_user(torch.arange(2),torch.zeros((2,136)),h[:2])
            k = model.encode_item(torch.zeros((2,3),dtype=torch.long),torch.randn(2,6))
            self.assertTrue(torch.isfinite(q@k.T).all())
            (q@k.T).sum().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
