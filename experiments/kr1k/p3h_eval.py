"""All ablations vs HyFormer with paired user bootstrap."""
import json
import numpy as np
from experiments.kr1k.p3e_eval import evaluate
from experiments.kr1k.p3h import OUT, MODES, ABLATE,GRID,SEEDS,WINDOWS,model,config
from experiments.kr1k.p3h_data import STREAMS


def report(w):
    files={'hy_selected':(OUT,'hy_best')}
    for k in ('din','long','hy'):
        for mode in MODES:
            if (k,mode)!=('hy','best'):
                files['hy_'+k+'_'+mode]=(OUT,k+'_'+mode)
    for mode in ABLATE:
        files['hy_'+mode]=(OUT,'hy_'+mode)
    files['hy_reference']=(OUT.parent/'e','long_transfer')
    result=evaluate(w,files=files,out=OUT,plans=GRID)
    result['selection']['hy']=config(w,'hy',OUT,GRID)
    coverage={}
    for d in WINDOWS[w]:
        with np.load(OUT.parent/f'day_{d}_42.npz') as f:
            u=f['users']
        x=np.load(OUT/f'seq{d}.npy')[u]
        coverage[d]={}
        off=0
        for field,n in STREAMS:
            count=(x[:,off:off+n,0]>0).sum(1)
            coverage[d][field]=[len(u),int((count>0).sum()),float(count.mean()),int((count==n).sum())]
            off+=n
        for s in SEEDS:
            for label,(folder,stem) in files.items():
                if folder==OUT:
                    log=result['runs'][f'{w}_{s}_{stem}']
                    np.testing.assert_allclose(log['curve'][-1]['daily'][str(d)],result['daily'][d][s][label])
    result['coverage']=coverage
    return result


if __name__=='__main__':
    data={w:report(w) for w in ('april','may')}
    data['params']={k:sum(p.numel() for p in model(k,'best').parameters()) for k in ('din','long','hy')}
    data['fields']=['recall10','ndcg10','hit1','hits10','new_to10','new100']
    data['coverage_fields']=['queries','nonempty','mean_length','filled']
    data['migration_fields']=['gain_vs_hy','loss_vs_hy','new_gain_vs_hy','new_loss_vs_hy']
    data['labels']='hy_selected = tuned HyFormer, hy_reference = original P3e transfer, hy_<model>_<arm> or hy_<ablation>'
    (OUT.parent.parent/'p3h_results.json').write_text(json.dumps(data,indent=2,allow_nan=False))
