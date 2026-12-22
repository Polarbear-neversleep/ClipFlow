"""Offline tables from archived P5 revival metrics; no server dependencies."""
from pathlib import Path
import json
import numpy as np
R=Path('results/p5r')

def summary(section):
    lock=json.loads((R/f'{section}_lock.json').read_text())
    info=json.loads((R/f'{section}.json').read_text())
    print(section,lock['picks'])
    print('arm val R10 N10 top1 tower hits per-day-N10')
    for k,row in info['avg'].items():
        r100,r10,n10=row['metrics']
        assert np.isclose(r100,info['avg']['din_base']['metrics'][0])
        hits=sum(v[2] for v in row['sources'].values())
        tower=row['sources']['tower_new'][2]
        days=np.array([v[k]['metrics'][2] for v in info['daily'].values()]).reshape(2,4).mean(0)
        print(k,round(lock['arms'].get(k,{}).get('val',0),6),round(100*r10,5),round(n10,6),
              round(row['top1']*100,3),tower,hits,days.round(5))

if __name__=='__main__':
    for section in ('common','behavior','extended'):
        if (R/f'{section}.json').exists():summary(section)
