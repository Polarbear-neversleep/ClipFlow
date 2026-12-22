"""Local report. No GPU or original logs needed."""
import json
from pathlib import Path
import numpy as np
D=Path('results/p6')

def main():
    lock=json.loads((D/'lock.json').read_text())
    report=json.loads((D/'result.json').read_text())
    picks=list(lock['picks'].values())+[lock['structure']]
    print(picks)
    print('name epoch validation-N10 R10% N10 top1% tower hits')
    for name,v in report['avg'].items():
        a=lock['arms'][name]
        sources=v['sources']
        for pool,before,after,arrived,lost in sources.values():
            assert after==before+arrived-lost and after<=pool
        print(name,a['epoch'],round(a['val'][2],6),round(v['metrics'][1]*100,5),round(v['metrics'][2],6),
              round(v['top1']*100,3),sources['tower_new'][2],sum(x[2] for x in sources.values()))
    for name in dict.fromkeys(picks+['hy_slow50','din_fast50','long_fast50']):
        days=np.array([r[name]['metrics'][1:]+[r[name]['sources']['tower_new'][2]] for r in report['daily'].values()]).reshape(2,4,3)
        print(name,'days',days.mean(0).round(6).tolist(),'seeds',days.mean(1).round(6).tolist())

if __name__=='__main__':main()
