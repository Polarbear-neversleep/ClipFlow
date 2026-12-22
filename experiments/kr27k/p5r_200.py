"""Extra matched 200-event experiment. Keeps the original search decision separate."""
import sys,time,subprocess
from clipflow.ranking.fine.hybrid import GRID,jobs,SEEDS,FAMILIES,R

if __name__=='__main__':
    GRID['full']=(200,.001)
    if sys.argv[1]=='eval':
        import experiments.kr27k.p5r_eval as e
        e.main('extended')
    else:
        jobs([k+':full' for k in sys.argv[1:]])
