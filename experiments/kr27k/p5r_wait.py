"""Start replay only when every predeclared arm in its section is ready."""
import time,subprocess,sys
from clipflow.ranking.fine.hybrid import R,GRID,FAMILIES,EXTRA,SEEDS
from experiments.kr27k.p5r_eval import path

pending={'common':[(k,a) for k in FAMILIES for a in GRID],
         'behavior':[('din' if a in ('click','like','dual') else 'hy',a) for a in EXTRA]+[('hy','base')]}
deadline=time.monotonic()+7200
while pending:
    assert time.monotonic()<deadline
    for name,arms in list(pending.items()):
        if all(path(k,a,s).with_suffix('.json').exists() for k,a in arms for s in SEEDS):
            print('starting',name,flush=True)
            subprocess.run([sys.executable,'-u','-m','experiments.kr27k.p5r_eval',name],check=True)
            del pending[name]
    if pending:time.sleep(20)
