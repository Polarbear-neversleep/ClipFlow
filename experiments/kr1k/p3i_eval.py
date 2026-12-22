"""Paired ranking metrics and behavioral intervention diagnostics."""
import json
import numpy as np
import torch
from experiments.kr1k.p3i import FILTERS,GATES,Gated,OUT,OLD,ROOT,SEEDS,GRID,WINDOWS,data,modified
from experiments.kr1k.p3d import dates
from experiments.kr1k.p3e_eval import evaluate


@torch.inference_mode()
def gate_stats(w,s,mode,va):
    variant=mode.split('_')[-1]
    m=Gated(variant)
    ck=torch.load(OUT/f'{w}_{s}_hy_{mode}.pt',map_location='cpu',weights_only=True)
    m.load_state_dict(ck['state'])
    m.eval().cuda()
    saved=[]
    original=m.behavior_gate
    def average(fields,means):
        g=original(fields,means)
        saved.append(g.cpu())
        return g.mean(1,keepdim=True).expand_as(g)
    m.behavior_gate=average
    scores=[]
    for batch in zip(*(a.split(128) for a in va[:-1])):
        scores.append(m(*batch).cpu())
    if variant=='candidate':
        np.savez(OUT/f'{w}_{s}_hy_{mode}_mean.npz',users=va[0].cpu().numpy(),scores=torch.cat(scores).numpy())
    g=torch.cat(saved)
    return dict(mean=g.mean((0,1)).tolist(),within=g.std(1).mean(0).tolist(),
                between=g.mean(1).std(0).tolist())


def compare(w):
    files={'hy_selected':(OUT,'hy_base')}
    for mode in FILTERS[1:]+GATES:
        files['hy_'+mode]=(OUT,'hy_'+('combined' if mode=='both' else mode))
    for mode in ['single','no_click','no_like']:
        files['hy_'+mode]=(OLD,'hy_'+mode)
    for mode in ['candidate','both_candidate']:
        files['hy_'+mode+'_mean']=(OUT,'hy_'+mode+'_mean')
    gates={}
    lengths={}
    for s in SEEDS:
        with np.load(OUT/f'{w}_{s}_hy_base.npz') as a,np.load(OLD/f'{w}_{s}_hy_best.npz') as b:
            np.testing.assert_array_equal(a['scores'],b['scores'])
        va=data(w,s,False)[1]
        changed=modified(va,WINDOWS[w],s,'both')
        gates[s]={k:gate_stats(w,s,k,changed if k.startswith('both_') else va)
                            for k in GATES if not k.endswith('half')}
        if s==SEEDS[0]:
            for mode in FILTERS:
                batch=va if mode=='base' else modified(va,WINDOWS[w],s,mode)
                lengths[mode]=[(part>0).sum(1).float().mean().item() for part in batch[4].split([200,100,20],1)]
    result=evaluate(w,files=files,out=OLD,plans=GRID)
    result['runs']={p.stem:json.loads(p.read_text()) for p in OUT.glob(w+'_*.json') if not p.stem.endswith('_both') or p.stem.endswith('_rand_both')}
    result.update(selection={},gates=gates,lengths=lengths)
    for s in SEEDS:
        for mode in FILTERS+GATES:
            label='combined' if mode=='both' else mode
            r=result['runs'][f'{w}_{s}_hy_{label}']
            for d in WINDOWS[w]:
                np.testing.assert_allclose(r['curve'][-1]['daily'][str(d)],
                    result['daily'][d][s]['hy_'+('selected' if mode=='base' else mode)])
    return result


if __name__=='__main__':
    torch.set_float32_matmul_precision('high')
    result={w:compare(w) for w in ('april','may')}
    result['audit']=json.loads((ROOT.parent/'p3i_audit.json').read_text())
    result['fields']=['recall10','ndcg10','hit1','hits10','new_to10','new100']
    result['gate_order']=['click','like']
    result['migration_fields']=['gain','loss','new_gain','new_loss']
    result['audit_fields']=['same_row','same_video','older_than_long']
    result['baseline']='hy_selected = P3h HyFormer tuned, trained again'
    (ROOT.parent/'p3i_results.json').write_text(json.dumps(result,indent=2,allow_nan=False))
