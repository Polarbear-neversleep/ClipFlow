"""Run locally with JSONs only. Report average event counts across the two seeds."""
from pathlib import Path
import json
import numpy as np

def summarize(root):
    hold=json.loads((root/'hold.json').read_text())
    audit=json.loads((root/'audit.json').read_text())
    print('CI R10 N10',hold['ci'])
    for k,avg in hold['mean'].items():
        print(k,np.round(avg,8))
        if k not in ('oracle','recall'):
            for s in (42,2026):
                info=json.loads((root/f'{k}_{s}.json').read_text())
                print(s,info['step'],np.round(np.array(info['curve'])[:,2],6),info.get('peak_MiB'))
        days=[]
        for d in audit['hold']:
            pair=[row[k]['metrics'] for key,row in hold['daily'].items() if key.startswith(str(d)+'_')]
            assert len(pair)==2
            days.append(np.mean(pair,0))
        print(np.round(days,7))
        if k=='oracle':
            continue
        rows=list(hold['daily'].values())
        sources=rows[0][k]['sources']
        table=np.array([np.sum([r[k]['sources'][s] for r in rows],0)/2 for s in sources])
        print(list(sources),hold['counts'])
        print(np.vstack([table,table.sum(0)]))
        print('wins',np.sum([np.array(r[k]['metrics'])>r['recall']['metrics'] for r in rows],0))
if __name__=='__main__':
    summarize(Path('results/p5'))
