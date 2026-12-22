"""Earlier-window robustness check, not a fresh blind test. Do not reuse May weights."""
import sys,json
import numpy as np
import torch
import clipflow.ranking.fine.hybrid as r
import experiments.kr27k.p5r_eval as e
import clipflow.ranking.fine.baseline as p

ARMS=[('din','base'),('din','length'),('din','full'),('hy','base'),('hy','slow'),('hy','length'),('long','length'),('din','like')]
TR=list(range(19105,19109))
VA=[19109]
DAYS=[19110,19111,19112]

def configure():
    r.R=e.R=r.P/'revive'/'early'
    r.TRAIN=p.TRAIN=TR
    r.VAL=p.VAL=VA
    r.GRID['full']=(200,.001)
    e.original=lambda k,a:False

def eval_early():
    torch.cuda.set_per_process_memory_fraction(.12)
    lock=e.lock(ARMS)
    (r.R/'early_lock.json').write_text(json.dumps(lock,indent=2))
    rows={}
    for s in r.SEEDS:
        for d in DAYS:
            a=p.load(d,s)
            route=e.attribution(a,d)
            row=rows[f'{d}_{s}']={}
            for k,arm in ARMS:
                z=e.predict(k,arm,s,d,a)
                _,row[k+'_'+arm]=e.measure(z,a,route)
            print(d,s,[round(v['metrics'][2],5) for v in row.values()])
    avg={}
    for name in row:
        stats=[q[name] for q in rows.values()]
        avg[name]={key:np.mean([x[key] for x in stats],0).tolist() for key in ('metrics','top1')}
        avg[name]['tower']=sum(x['sources']['tower_new'][2] for x in stats)/2
    print(avg)
    (r.R/'early.json').write_text(json.dumps(dict(train=TR,val=VA,days=DAYS,avg=avg,daily=rows),indent=2))

if __name__=='__main__':
    configure()
    if sys.argv[1]=='eval':
        eval_early()
    else:
        r.jobs([':'.join(ARMS[int(j)]) for j in sys.argv[1:]])
