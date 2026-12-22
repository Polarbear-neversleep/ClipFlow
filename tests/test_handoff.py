import unittest

import numpy as np
import torch

from experiments.kr1k.handoff import Ranker, score
from experiments.kr1k.evaluate_handoff import compare


class HandoffTest(unittest.TestCase):
    def test_new_and_displaced(self):
        a = np.arange(100)
        b = a.copy()
        b[1] = 105
        pools = np.stack([a,b])[:,None,:]
        values = compare(pools,np.array([1,105,999]),np.array([3]),
                         np.broadcast_to(a,pools.shape))
        np.testing.assert_allclose(values[:,0,0],1/3)
        np.testing.assert_array_equal(values[1,0,4:9],[1,1,1,1,1])

    def test_identical_keys_match_dense(self):
        torch.manual_seed(42)
        models = {mode:Ranker(mode,[4,5,10,9]).eval() for mode in ("mean","din")}
        tags = np.array([1,1,2,3])
        duration = np.array([2,2,1,4])
        tab = np.array([1,2,3])
        users = np.array([1,2])
        h = np.zeros((3,50),dtype="int32")
        h[:,0] = 1
        p = np.array([[[0,1],[2,3]],[[2,0],[1,2]]])
        q = score(models,users,p,tab,h,tags,duration)
        for k,m in models.items():
            rows = np.array([[u+1,tab[u],tags[v],duration[v],*h[u]]
                             for pool in p for u,vs in zip(users,pool) for v in vs])
            with torch.no_grad():
                expected = m(torch.tensor(rows))[:,0].numpy()
            np.testing.assert_allclose(q[k].ravel(),expected,atol=1e-6)
