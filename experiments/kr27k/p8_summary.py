"""Local tables, including directional checks and paired comparisons."""
import json
from pathlib import Path
import numpy as np
R=Path('results/p8')

def read(key):
    return json.loads((R/f'{key}.json').read_text())

def summarize():
    man=read('manifest')
    rows=read('fixed')
    extra=read('selected')
    print({k:(v['parent'],v['winner']) for k,v in man['locks'].items()})
    print('arm  valR% valN  R% N top1% tower hits | chosen epoch R% N')
    for k,row in rows['avg'].items():
        meta=man['keys'][k]
        val=meta['curve'][1]
        s=row['sources']
        assert all(b+g-l==f<=a for a,b,f,g,l in s.values())
        test=extra['avg'][k]['metrics']
        print(k,round(100*val[1],5),round(val[2],6),round(100*row['metrics'][1],5),round(row['metrics'][2],6),
              round(100*row['top1'],3),s['tower_new'][2],sum(v[2] for v in s.values()),'|',
              meta['epoch'],round(test[1]*100,5),round(test[2],6))
    for k in dict.fromkeys(['lite200']+[v['winner'] for v in man['locks'].values()]):
        a=np.array([r[k]['metrics'][1:]+[r[k]['sources']['tower_new'][2]] for r in rows['daily'].values()]).reshape(2,4,3)
        print(k,'days',a.mean(0).round(7).tolist(),'seeds',a.mean(1).round(7).tolist())
    for key in ('cost','cost_lite200'):
        if (R/f'{key}.json').exists():show_cost(read(key))

def show_cost(c):
    print(c['key'])
    for size in ('1','128'):
        print(size,c[size]['cache_per_user'],{k:[round(v[m],3) for m in ('p50','p95')] for k,v in c[size]['times'].items()})
    for m in ['fp32','bf16']:
        a=[r[m] for r in c['days'].values()]
        print(m,max(r['max_abs'] for r in a),[sum(r[k] for r in a) for k in ('n','same_order','same_set')],
              np.mean([r['score']['metrics'] for r in a],0))
if __name__=='__main__':summarize()
