"""Continue with matched task-head ablations after locking the source stage."""
import sys,json,time
import torch
from experiments.kr27k.p8 import R,BASE,SEEDS,path,run,setup,wait_until,select

TASKS=['shared','mmoe_only','mmoe','ple_only','ple']

def previous():
    wait_until(lambda:(R/'lock_source.json').exists())
    pick=json.loads((R/'lock_source.json').read_text())
    # Negative control is ineligible for deployment.
    if pick['winner']=='random_source':
        pick=select(pick['parent'],['source','source_gate'])
    parent=pick['winner']
    cfg=json.loads(path(parent,42).with_suffix('.json').read_text()).get('config',dict(time='off',loss='ce'))
    return parent,cfg

def main(j):
    parent,cfg=previous()
    setup()
    for s in SEEDS:
        a=TASKS[j]
        run(a,dict(cfg,task=a),s)
        torch.cuda.empty_cache()
    if j==0:
        wait_until(lambda:all(path(k,s).with_suffix('.json').exists() for k in TASKS for s in SEEDS))
        sel=select(parent,TASKS)
        tmp=R/'task.tmp'
        tmp.write_text(json.dumps(sel,indent=2))
        tmp.replace(R/'lock_task.json')
        print('selected',sel['winner'])

if __name__=='__main__':main(int(sys.argv[1]))
