"""Use original prediction files as controls and verify daily scores from scratch."""
import json
import numpy as np
from experiments.kr1k.p3j import ARMS,SEEDS,GRID,ROOT,OLD,OUT,WINDOWS
from experiments.kr1k.p3e_eval import evaluate
from experiments.kr1k.p3j_scale import rms


def compare(w):
    files={'hy_selected':(OLD,'hy_best'),'hy_single':(OLD,'hy_single'),
           'hy_filtered':(ROOT/'i','hy_both_half')}
    files.update({'hy_'+arm:(OUT,'hy_'+arm) for arm in ARMS})
    result=evaluate(w,files=files,out=OLD,plans=GRID)
    result['runs']={}
    result['selection']={}
    counts=[]
    for d in WINDOWS[w]:
        with np.load(ROOT/f'day_{d}_42.npz') as p,np.load(OUT/f'events{d}.npz') as f:
            z=f['merged'][p['users'],:,3]
            counts.append(np.stack([(z==j).sum(1) for j in range(1,8)],1))
    result['mean_token_counts_by_code']=np.concatenate(counts).mean(0).tolist()
    for s in SEEDS:
        for name,(folder,stem) in files.items():
            key=f'{w}_{s}_{stem}'
            trial=json.loads((folder/f'{key}.json').read_text())
            result['runs'][key]=trial
            point=trial['curve'][-1]
            assert trial['plan']=='cos' and point['step']==(285 if w=='april' else 146)
            for d in WINDOWS[w]:
                np.testing.assert_allclose(point['daily'][str(d)],result['daily'][d][s][name])
    result['scales']={p.stem:rms(p) for arm in ('bits','scaled') for p in OUT.glob(f'{w}_*_hy_{arm}.pt')}
    return result


if __name__=='__main__':
    result={w:compare(w) for w in ('april','may')}
    result['fields']=['recall10','ndcg10','hit1','hits10','new_to10','new100']
    result['migration_fields']=['gain','loss','new_gain','new_loss']
    result['baseline']='hy_selected = P3h three streams'
    (ROOT.parent/'p3j_results.json').write_text(json.dumps(result,indent=2,allow_nan=False))
