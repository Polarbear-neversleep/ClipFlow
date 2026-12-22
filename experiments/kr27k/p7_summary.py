"""Read locally mirrored P7 summaries without importing GPU dependencies."""
import json
from pathlib import Path
import numpy as np
R=Path('results/p7')

def show(mode,lock):
    data=json.loads((R/f'{mode}.json').read_text())
    print(mode,'epoch R10% N10 Top1% Tower total peakMiB daily_R10% daily_N10 daily_Tower')
    for k,row in data['avg'].items():
        s=row['sources']
        for pool,before,after,new,gone in s.values():
            assert after==before+new-gone and after<=pool
        a=np.array([v[k]['metrics'][1:]+[v[k]['sources']['tower_new'][2]] for v in data['daily'].values()])
        d=a.reshape(2,4,3).mean(0)
        print(k,lock[k]['epoch'] if mode=='selected' else 2,round(row['metrics'][1]*100,5),
              round(row['metrics'][2],6),round(row['top1']*100,3),s['tower_new'][2],sum(x[2] for x in s.values()),
              round(lock[k]['peak'],1),(d[:,0]*100).round(4),d[:,1].round(5),d[:,2])
    for k,x in data['ci'].items():
        print(k,(np.array(x)*[[100],[1]]).round(6).tolist())

def main():
    lock=json.loads((R/'lock.json').read_text())
    for mode in ('fixed','selected'):show(mode,lock)
    costs=[json.loads(f.read_text()) for f in sorted(R.glob('cost*.json'))]
    for k in ('infer1','infer128','train128'):
        print(k,'p50(ms) p95(ms) tempMiB')
        for name in costs[0][k]:
            samples=np.concatenate([c[k][name]['samples'] for c in costs])
            print(name,np.quantile(samples,[.50,.95]).round(3),
                  round(max(c[k][name]['temp_MiB'] for c in costs),3),
                  'run medians',[round(c[k][name]['p50'],3) for c in costs])
if __name__=='__main__':main()
