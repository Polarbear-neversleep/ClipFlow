import unittest

import numpy as np
import torch

from experiments.kr1k.p3_train import newest_first
from experiments.kr1k.p3b_eval import anchor
from experiments.kr1k.p3b import criterion,position_extension
from experiments.kr1k.p3_models import Ranker,list_loss


class HistoryTest(unittest.TestCase):
    def test_time_order(self):
        old = np.array([[[1,3],[2,4],[0,0]],[[0,0],[0,0],[0,0]],[[2,1],[3,1],[4,1]]])
        latest = newest_first(old)
        np.testing.assert_array_equal(latest[:,:,0],[[2,1,0],[0,0,0],[4,3,2]])
        np.testing.assert_array_equal(newest_first(latest),old)

    def test_anchor(self):
        a = np.array([[3,1,4,2],[1,2,3,4]])
        np.testing.assert_array_equal(anchor(a,np.array([4,1])),[[4,3,1,2],[1,2,3,4]])

    def test_auxiliary(self):
        z=torch.randn(4,100,3)
        y=torch.randint(2,z.shape).float()
        for flag in (True,False):
            torch.testing.assert_close(criterion(z,y,.2*flag,.1*flag),list_loss(z,y,flag))

    def test_extension(self):
        for mode in ("longer_noprior","onetrans_noprior"):
            m=Ranker(mode,15)
            old=m.unified.position.weight.detach().clone()
            position_extension(m,42)
            torch.testing.assert_close(m.unified.position.weight[:50],old)
            inputs=[torch.arange(2),torch.ones(2,3,2,dtype=torch.long),
                    torch.ones(2,200,2,dtype=torch.long),torch.zeros(2,3,15)]
            self.assertTrue(torch.isfinite(m(*inputs)).all())
