import json
import unittest
from pathlib import Path
import numpy as np
from clipflow.ranking.fusion import fit, norm, predict, VA, HOLD, SEEDS


class Fusion(unittest.TestCase):
    def test_time(self):
        with self.assertRaises(AssertionError):
            fit(VA + HOLD, SEEDS[0])

    def test_constant_and_scale(self):
        values = np.array([[1., 2., 3.], [2., 2., 2.]])
        np.testing.assert_allclose(norm(values), norm(3*values+2))
        self.assertFalse(norm(values)[1].any())

    def test_bonus(self):
        data = dict(base=np.zeros((1,3)), outside=np.array([[False,True,False]]))
        np.testing.assert_allclose(predict(data, {}, 'bonus', .025), [[0,.025,0]])

    def test_replay(self):
        root = Path(__file__).resolve().parents[1] / 'results'
        summary = json.loads((root/'p12/summary.json').read_text())
        self.assertEqual(len(summary['daily']), len(HOLD)*len(SEEDS))
        for key, rows in summary['daily'].items():
            day, seed = key.split('_')
            previous = json.loads((root/f'p11/result_dcn_{seed}_{day}.json').read_text())
            baseline = rows['equal']
            np.testing.assert_allclose(baseline['metrics'], previous['arms']['blend']['metrics'], atol=1e-10)
            for row in rows.values():
                self.assertEqual(row['metrics'][0], baseline['metrics'][0])
                self.assertEqual(row['total'], baseline['total']+row['gain']-row['lost'])
                self.assertLessEqual(row['outside'],row['total'])
