import json
import unittest
from pathlib import Path
import numpy as np
from clipflow.reranking.mmr import rerank, diversity, GRID


class DiversityTest(unittest.TestCase):
    def test_unknown(self):
        authors=np.arange(10)[None,:]
        tags=np.array([[0,0,1]+[-1]*7])
        preferences=np.array([[.3,.4,.3]])
        values=diversity(authors,tags,preferences)
        np.testing.assert_allclose(np.array(values).ravel(),[0,10,2,2/3,.7,.7])

    def test_greedy(self):
        scores=np.array([[2.,1.99,1.98]+[1.]*9])
        labels=np.array([[1,1,2]+[3]*9])
        result=rerank(scores,labels,labels,np.zeros_like(scores),*GRID['mmr0.05'])
        np.testing.assert_array_equal(result[0,:3],[0,2,1])
        capped=rerank(scores,labels,labels,np.zeros_like(scores),*GRID['author'])
        self.assertEqual(len(np.unique(capped)),10)
        self.assertEqual(len(np.unique(labels[0,capped[0,:3]])),3)

    def test_frozen(self):
        root=Path(__file__).resolve().parents[1]/'results'
        data=json.loads((root/'p14/replay.json').read_text())
        lock=json.loads((root/'p14/select.json').read_text())
        previous=json.loads((root/'p13/replay.json').read_text())
        self.assertEqual(data['winner'],lock['winner'])
        for key,row in data['daily'].items():
            day,seed,hour=key.split('_')
            ref=previous['daily'][day+'_'+seed][hour]['fresh20']
            self.assertEqual(row['n'],ref['n'])
            np.testing.assert_allclose(row['base'][:3],ref['mean'])
            for name in lock['picks']:
                self.assertEqual(row[name][0],row['base'][0])
                self.assertEqual(row['mmr0.05'][10],row['base'][10])
