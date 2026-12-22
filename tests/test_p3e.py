import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile
import json
from experiments.kr1k.p3e import factor, PLANS, config, packs, WINDOWS
import torch


class TestTemporal(unittest.TestCase):
    def test_schedule(self):
        for plan in PLANS:
            path=[factor(plan,i,16) for i in range(16)]
            self.assertEqual(path,sorted(path,reverse=True))
            self.assertEqual(path[0],1.)
            self.assertAlmostEqual(path[-1],.1 if plan in ('cos','both') else 1.)

    def test_selection(self):
        with tempfile.TemporaryDirectory() as d,patch('experiments.kr1k.p3e.OUT',Path(d)):
            for p in PLANS:
                curve=[dict(n=.2,fraction=1),dict(n=.2,fraction=.5)]
                if p=='cos':
                    curve.append(dict(n=.3,fraction=2))
                (Path(d)/f'april_42_din_{p}.json').write_text(json.dumps(dict(plan=p,curve=curve)))
            self.assertEqual(config('april','din'),('cos',dict(n=.3,fraction=2)))

    def test_time(self):
        for window in ('early','april','may'):
            days=[]
            def fake(ds,seed):
                days.append(ds)
                return [None,None,None,torch.zeros(2,2,12)],None
            with patch('experiments.kr1k.p3e.get',fake):
                packs(window,42,True)
                packs(window,42,False)
            self.assertEqual(days[0]+days[1],days[2])
            self.assertLess(max(days[0]),min(days[1]))
            self.assertLess(max(days[2]),min(days[3]))
            self.assertLess(max(days[3]),20220505)
