import unittest
import numpy as np
import pandas as pd
import torch

from experiments.kr1k.pilot import Ranker, split, history, retrieval, evaluate, replay_metrics
from clipflow.evaluation.metrics import recommendation_ndcg_at_k


class PilotTest(unittest.TestCase):
    def setUp(self):
        self.events = pd.DataFrame([
            (1, 1, 1, 0, 1), (1, 2, 1, 1, 1), (1, 3, 1, 0, 0),
            (1, 1, 2, 0, 1), (1, 4, 2, 0, 1), (1, 5, 2, 1, 1),
            (1, 6, 3, 0, 1)
        ], columns=["user_id", "video_id", "date", "is_rand", "long_view"])

    def test_random_and_future_excluded(self):
        before, natural, random = split(self.events, 2)
        self.assertEqual(natural.video_id.tolist(), [1,4])
        self.assertEqual(random.video_id.tolist(), [5])
        h = history(before, 2, np.arange(7))
        self.assertEqual(h.sum(), 1)
        r = retrieval(before, natural, 2, np.arange(7))
        self.assertEqual(r["catalog_coverage"], .5)
        self.assertEqual(r["popular_recall100"], .5)
        self.assertEqual(r["author_mix_recall100"], .5)

    def test_full_denominator_and_duplicate(self):
        self.assertAlmostEqual(recommendation_ndcg_at_k([1,1], {1,2}, 10), 1/(1+1/np.log2(3)))

    def test_empty_history(self):
        x = torch.zeros((3,54), dtype=torch.int32)
        x[:,:4] = 1
        for mode in ("mean", "din", "unified"):
            model = Ranker(mode, [3]*4)
            logits = model(x)
            self.assertEqual(logits.shape, (3,3))
            self.assertTrue(torch.isfinite(logits).all())
            logits.sum().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_single_class(self):
        stats = evaluate(np.ones((3,54)), np.zeros((3,3)), np.full((3,3), .3))
        self.assertIsNone(stats["is_like"]["auc"])
        self.assertIsNone(stats["logged_long_ndcg10"])

    def test_replay_and_gauc(self):
        r = replay_metrics([(0, [5, 8], {8, 9})], np.array([.1,.9]))
        self.assertEqual(r["recall10"], .5)
        x = np.array([[1], [1], [2], [2], [2]])
        y = np.array([[0,1,0],[1,0,0],[1,0,1],[0,0,1],[0,0,0]])
        p = np.repeat(np.array([[.1],[.9],[.5],[.5],[.5]]), 3, 1)
        self.assertAlmostEqual(evaluate(x,y,p)["long_gauc"], .7)


if __name__ == "__main__":
    unittest.main()
