import json
from pathlib import Path
import unittest
import numpy as np
from clipflow.retrieval.intraday import slot, HOUR, recent
from clipflow.evaluation.intraday import budget, columns, rerank, aggregate


class Intraday(unittest.TestCase):
    def test_cutoff(self):
        times=np.array([0,6*HOUR-1,6*HOUR,12*HOUR,18*HOUR])
        np.testing.assert_array_equal(slot(times,0),[0,0,6,12,18])
        np.testing.assert_array_equal(recent(5*HOUR,np.array([5*HOUR-1,5*HOUR])),[True,False])

    def test_budget(self):
        mask=budget(np.array([100,103,120,301]),20)
        np.testing.assert_array_equal(mask.sum(1),[0,3,20,20])
        for kind in ('hot','fresh','rising','mixed'):
            self.assertEqual(len(np.unique(columns(kind,20))),20)
        scores=np.column_stack([np.zeros((4,100)),np.where(mask,1.,-np.inf)])
        selected,order=rerank(scores,np.ones_like(scores))
        np.testing.assert_array_equal((selected>=100).sum(1),mask.sum(1))
        self.assertEqual(order.shape,(4,100))

    def test_results(self):
        folder=Path(__file__).resolve().parents[1]/'results'/'p13'
        replay=json.loads((folder/'replay.json').read_text())
        self.assertEqual(replay['winner'],json.loads((folder/'select.json').read_text())['winner'])
        self.assertEqual(replay['summary']['static']['positives'],12316386)
        self.assertEqual(replay['summary']['static']['top'],50059.5)
        for windows in replay['daily'].values():
            for hour,arms in windows.items():
                for row in arms.values():
                    self.assertEqual(row['top'],arms['static']['top']+row['gained']-row['lost'])
                    self.assertLessEqual(row['extra10'],row['extra100'])
                    self.assertLessEqual(row['extra100'],row['proposed'])
                    self.assertLessEqual(row['admitted'],20*row['n'])
                    if hour=='0':self.assertEqual(row,arms['static'])
                self.assertEqual(arms['fresh20']['new10'],arms['fresh20']['extra10'])
