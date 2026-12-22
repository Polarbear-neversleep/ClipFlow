import io
import unittest
import numpy as np
from clipflow.data.prepare_27k import logs,SCHEMA
from clipflow.data.partition import matching_ids
from clipflow.retrieval.popular import rank,measure


class P4Tests(unittest.TestCase):
    def test_log(self):
        raw=(','.join(SCHEMA)+'\n3,2,20220426,1650902400000,1,0,1,0,0\n').encode()
        batch,_=next(logs(io.BytesIO(raw),0))
        self.assertEqual(len(batch),1)
        with self.assertRaises(ValueError):
            next(logs(io.BytesIO(raw),1))

    def test_id(self):
        got=matching_ids([[5,1],[4,1],[3,3]],[[4,1],[4,1],[5,1]])
        self.assertEqual(got.tolist(),[2,-1,-1])

    def test_ties(self):
        self.assertEqual(rank(np.array([1,1,2,1]),2).tolist(),[2,0])

    def test_full_denominator(self):
        m=measure(np.array([0,0,1,2]),np.array([0,3,1,2]),np.array([0,1]),2,
                  np.array([1,1,1,0],bool))
        self.assertEqual(m['active'],2)
        self.assertEqual(m['recall100'],.75)
        self.assertEqual(m['warm'],.75)
        self.assertAlmostEqual(m['ndcg10'],(1/(1+1/np.log2(3))+1/np.log2(3))/2)

    def test_personal_pool(self):
        from clipflow.retrieval.rules import evaluate
        users=np.array([1,3])
        truth=np.array([34000000,34000015,3*34000000+1])
        out=evaluate(np.tile(np.arange(100),(2,1)),users,truth,np.array([2,1]))
        self.assertEqual(out['recall100'],1.)
        self.assertEqual(out['recall10'],.75)
        self.assertEqual(out['hits'],3)
