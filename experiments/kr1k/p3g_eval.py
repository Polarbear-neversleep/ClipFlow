import json
import numpy as np
from experiments.kr1k.p3g import ROOT, OUT, ARMS, SEEDS
from experiments.kr1k.p3e import WINDOWS
from experiments.kr1k.p3e_eval import evaluate


def key(arm):
    return 'long_selected' if arm=='ce' else 'long_'+arm


def compare(w):
    files={key(a):(OUT,'long_'+a) for a in ARMS}
    result=evaluate(w,files=files)
    result['runs']={p.stem:json.loads(p.read_text()) for p in OUT.glob(w+'_*.json')}
    result['selection']={'long':result['selection']['long']}
    changes={}
    for s in SEEDS:
        prefix=f'{w}_{s}_long_'
        with np.load(ROOT/'e'/(prefix+'transfer.npz')) as f:
            baseline=f['scores']
        for arm in ARMS:
            with np.load(OUT/(prefix+arm+'.npz')) as f:
                scores=f['scores']
            if arm=='ce':
                np.testing.assert_array_equal(scores,baseline)
            off=0
            for day in WINDOWS[w]:
                with np.load(ROOT/f'day_{day}_{s}.npz') as f:
                    y,new=f['y'][:,:,0]>0,f['new']
                ix=slice(off,off+len(y))
                off+=len(y)
                r,t=[np.argsort(np.argsort(-p[ix],axis=1,kind='stable'),axis=1) for p in (baseline,scores)]
                gain=y&(t<10)&(r>=10)
                lost=y&(r<10)&(t>=10)
                counts=np.array([(gain&(r<15)).sum(),(gain&(r>=15)&(r<30)).sum(),
                                 (gain&(r>=30)).sum(),(lost&(r<3)).sum(),(lost&(r>=7)).sum(),
                                 (gain&new&(r>=30)).sum()])
                changes[arm]=changes.get(arm,0)+counts/len(SEEDS)
            np.testing.assert_allclose(result['runs'][prefix+arm]['curve'][-1]['daily'][str(day)],
                                       result['daily'][day][s][key(arm)])
    for a,v in changes.items():
        np.testing.assert_allclose(v[:3].sum(),result['migration'][key(a)][0])
    result['changes']={a:v.tolist() for a,v in changes.items()}
    return result


if __name__=='__main__':
    data={w:compare(w) for w in ('april','may')}
    data['fields']=['recall10','ndcg10','hit1','hits10','new_to10','new100']
    data['migration_fields']=['gain','loss','new_gain','new_loss']
    data['change_fields']=['from11_15','from16_30','from31_100','lost1_3','lost8_10','new_from31_100']
    data['baseline']='long_selected = freshly trained list CE with P3e transfer policy'
    data['boundary']=json.loads((ROOT.parent/'p3g_boundary.json').read_text())
    (ROOT.parent/'p3g_results.json').write_text(json.dumps(data,indent=2,allow_nan=False))
