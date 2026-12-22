import unittest
import json
from pathlib import Path
import numpy as np
from clipflow.evaluation.replay import bounded,greedy,TEST,HOLD
from clipflow.data.partition import MS,OFFSET


class LockedReplay(unittest.TestCase):
    def test_reports(self):
        root=Path(__file__).resolve().parents[1]/'results'/'p15'
        for name,days in [('development',HOLD),('final',TEST)]:
            report=json.loads((root/(name+'.json')).read_text())
            windows=report['windows']
            self.assertEqual(set(windows),{f'{day}_{seed}_{hour}' for day in days
                                           for seed in (42,2026) for hour in (0,6,12,18)})
            counts=[row['n'] for row in windows.values()]
            self.assertEqual(sum(counts),report['requests']*2)
            values=np.average([row['means'] for row in windows.values()],axis=0,weights=counts)
            values[:,7:]*=report['requests']
            for arm,row in zip(report['arms'],values):
                expected=[report['summary'][arm][field] for field in report['fields']]
                np.testing.assert_allclose(row,expected,atol=1e-10)

    def test_exact(self):
        rng=np.random.default_rng(42)
        for spread in [.001,1.,100.]:
            scores=-np.sort(rng.normal(size=(256,100)).astype('f')*spread,axis=1)
            scores[0]=0
            tags=rng.integers(-1,10,size=scores.shape)
            np.testing.assert_array_equal(bounded(scores,tags),greedy(scores,None,tags,None,0,.05,0))

    def test_days(self):
        self.assertGreater(min(TEST),max(HOLD)+1)
        self.assertEqual(str(np.datetime64('1970-01-01')+min(TEST)),'2022-05-06')
        self.assertEqual(str(np.datetime64('1970-01-01')+max(TEST)),'2022-05-08')

    def test_order(self):
        with self.assertRaises(ValueError):
            bounded(np.arange(100)[None,:],np.ones((1,100)))
