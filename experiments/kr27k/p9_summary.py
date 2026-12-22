"""Summarize mirrored development JSON only."""
from pathlib import Path
import json
import numpy as np

def aggregate(folder=Path('results/p9')):
    raw=json.loads((folder/'audit.json').read_text())
    reach=json.loads((folder/'reach.json').read_text())
    assert set(raw)=={f'{d}_{s}' for d in range(19113,19117) for s in (42,2026)}
    rows=list(raw.values())
    def reduce(values,k=''):
        if isinstance(values[0],dict):
            return {key:reduce([v[key] for v in values],key) for key in values[0]}
        mean=k in ('union_size','recall','oracle_r','oracle_n','before','metrics','top1','bands_avg','prior_items','week_items')
        return (np.mean(values,0) if mean else np.sum(values,0)/2).tolist()
    for row in rows:
        assert row['truth']==sum(v['hits'] for v in row['loss'].values())
        assert row['stages']['final']['hits']==row['loss']['rank']['hits']+row['loss']['hit']['hits']
    for k,row in raw.items():
        assert reach[k.split('_')[0]]['2000']['hits']==row['stages']['hot2000']['hits']
    info=reduce(rows)
    budget=json.loads((folder/'budget.json').read_text())
    assert set(raw)==set(budget)
    for key,row in budget.items():
        np.testing.assert_allclose(row['pair5']['metrics'],raw[key]['before'],atol=1e-12)
        for item in row.values():
            assert item['hits']-row['pair5']['hits']==item['gain']-item['lost']
    info['budget']=reduce(list(budget.values()))
    for name,r in info['budget'].items():
        r['wins']=sum(b[name]['metrics'][0]>b['pair5']['metrics'][0] for b in budget.values())
    info['rank']['bands']=np.mean([v['rank']['bands'] for v in rows],0).tolist()
    info['daily']={d:reduce([raw[f'{d}_{s}'] for s in (42,2026)])['loss'] for d in reach}
    info['reach']={k:{q:float(np.mean([r[k][q] for r in reach.values()]) if q=='macro' else sum(r[k][q] for r in reach.values())) for q in v} for k,v in next(iter(reach.values())).items()}
    return info

if __name__=='__main__':
    a=aggregate()
    Path('results/p9/summary.json').write_text(json.dumps(a,indent=2,allow_nan=False))
    for k in ('truth','users','exposures','long_rows','prior_items','week_items','union_size','slices','bands','flow','by_user','before','rank','reach'):
        print(k,a[k])
    for key in ['stages','loss']:
        for k,r in a[key].items():
            print(k,r['hits'],round(r['hits']/a['truth']*100,4),round(100*r['recall'],5),r['lists'],r['cap10'],round(r['oracle_r']*100,5),round(r['oracle_n'],6))
    for k,r in a['daily'].items():print(k,[v['hits'] for v in r.values()])
    for k,v in a['budget'].items():print(k,v)
