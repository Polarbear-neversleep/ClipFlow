import unittest

import numpy as np
import pandas as pd
import torch

from experiments.kr1k.channels import item_cf, transitions, top_sparse
from experiments.kr1k.evaluate_channels import mix
from clipflow.retrieval.tower import TwoTower, user_features
from experiments.kr1k.tower_control import protect, rotate


class ChannelsTest(unittest.TestCase):
    def test_control(self):
        base = list(range(100))
        for mixed in [list(range(10,110)),list(range(10,100))+list(range(10))]:
            guarded = protect(base,mixed)
            self.assertEqual(len(set(guarded)),100)
            self.assertEqual(guarded[:10],base[:10])
        perm = rotate(100,20220501)
        self.assertFalse(np.any(perm==np.arange(100)))
        np.testing.assert_array_equal(np.sort(perm),np.arange(100))

    def test_no_self_vote_or_repeated_vote(self):
        frame = pd.DataFrame({"user_id":[0,0,1,1,1,2],"video_id":[0,1,0,2,2,1]})
        neighbors, z = item_cf(frame,frame,np.arange(3))
        self.assertEqual(neighbors[0,0],0)
        self.assertAlmostEqual(float((neighbors[0]@z)[0,2]),1/np.sqrt(2),places=5)

    def test_pair_boundaries(self):
        log = pd.DataFrame({"user_id":[0,0,0,0,1],"video_id":[0,1,2,3,4],
                            "time_ms":[100,100,101,1800102,1800103]})
        lookup = transitions(log,log)
        self.assertEqual(lookup[0],[(2,.5)])
        self.assertEqual(lookup[1],[(2,1)])
        self.assertFalse(lookup[2] or lookup[3])

    def test_mix(self):
        base = list(range(100))
        self.assertEqual(mix(base,[],5),base)
        out = mix(base,[1,2,101,102],5)
        self.assertEqual(out[:88],base[:88])
        self.assertEqual(out[90:],base[90:])
        self.assertEqual(out[88:90],[101,102])
        self.assertEqual(top_sparse(np.array([2,1,0]),np.array([2,2,3]),{0}),[1,2])

    def test_features_and_tower(self):
        m = TwoTower()
        items = np.array([[0,0,0],[2,1,4]])
        h = user_features(pd.DataFrame({"user_id":[0],"video_id":[1]}),items)
        self.assertAlmostEqual(h[0,2].item(),.1)
        self.assertEqual(h[1].sum(),0)
        q = m.query(torch.arange(2),h[:2])
        k = m.item(torch.tensor(items))
        self.assertTrue(torch.isfinite(q@k.T).all())
        torch.testing.assert_close(q.norm(dim=1),torch.ones(2))
