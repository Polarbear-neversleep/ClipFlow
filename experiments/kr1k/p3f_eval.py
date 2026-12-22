"""P3f frozen outer comparisons with matched source-free baselines first."""
import json
from experiments.kr1k.p3e_eval import evaluate
from experiments.kr1k.p3f import OUT, GRID, ROOT

if __name__=='__main__':
    files={}
    for k in ('din','long'):
        for mode in ('selected','flag','cross','shuffle'):
            files[k+'_'+mode]=(OUT,k+'_'+mode)
        files[k+'_transfer']=(ROOT/'e',k+'_transfer')
        files[k+'_short']=(ROOT/'e',k+'_selected')
    data={w:evaluate(w,files=files,out=OUT,plans=GRID) for w in ('april','may')}
    data['fields']=['recall10','ndcg10','hit1','hits10','new_to10','new100']
    data['migration_fields']=['gain','loss','new_gain','new_loss']
    (ROOT.parent/'p3f_results.json').write_text(json.dumps(data,indent=2,allow_nan=False))
