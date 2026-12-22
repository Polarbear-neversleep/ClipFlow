"""Fill earlier training dates only. Never replace P3 validation packs."""
import sys
from experiments.kr1k.channels import read
from experiments.kr1k.p3_replay import replay
from experiments.kr1k.p3_data import build_day, ROOT, SEEDS
from experiments.kr1k.p3b import build
from experiments.kr1k.p3c_time import build_time, C

if __name__=='__main__':
    data=read()
    for day in map(int,sys.argv[1:]):
        assert 20220412<=day<=20220421
        if (C/f'age{day}.npy').exists():
            continue
        replay(day,data)
        if not all((ROOT/f'day_{day}_{s}.npz').exists() for s in SEEDS):
            build_day(day,*data)
        build([day],data)
        build_time([day],data)
        print('ready',day,flush=True)
