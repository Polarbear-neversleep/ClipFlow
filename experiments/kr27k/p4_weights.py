"""Matched inference-only check for shifts in score dispersion under auxiliary losses."""
import json
from collections import deque
import torch
import numpy as np
from clipflow.retrieval.two_tower import Variant,features,update,context,sequence,blocks,gpu,SEEDS
from clipflow.data.partition import N,ROOT,MS,OFFSET,FIRST
from clipflow.retrieval.sparse import OUT,DAYS,M,positive
from experiments.kr27k.p4_negative import DEST
from experiments.kr27k.p4_negative_eval import MODES
from clipflow.retrieval.compare import score
from clipflow.retrieval.popular import WINDOWS


@torch.inference_mode()
def evaluate_day(d,x,recent,history):
    with np.load(ROOT/f'rule_{d}.npz') as f:
        users,fast,rule=f['users'],f['fast'],f['pool']
    u,v,_=positive(d)
    code=np.unique(u.astype(np.int64)*M+v)
    us,size=np.unique(code//M,return_counts=True)
    np.testing.assert_array_equal(us,users)
    off,truth=np.r_[0,size.cumsum()],code%M
    h=context(history,x)
    seq=sequence(history,x)
    prior=np.bincount(np.concatenate([r[0] for r in recent]),
            np.exp2((np.concatenate([r[1] for r in recent])-(d*MS-OFFSET))/10800000),minlength=M)[fast]
    tag_count=np.rint(100*h[users,:128]**2)
    prior=torch.as_tensor(np.log(prior*(1+tag_count[:,x[fast,0]]/10)),device='cuda',dtype=torch.float32)
    mask=torch.zeros_like(prior,dtype=torch.bool)
    for j,(a,b) in enumerate(blocks(history,users,fast)):
        mask[j*64+a.cuda(),b.cuda()]=True
    uid,feats,tags,item=gpu(users,h[users],seq[users],x[fast])
    result={}
    for mode in MODES:
        for seed in SEEDS:
            path=(OUT if mode=='base' else DEST)/f'tower{d}_{seed}_{mode}.npz'
            model=Variant('attention' if mode.endswith('attention') else 'base')
            model.user=torch.nn.Embedding(N,24)
            model.load_state_dict(torch.load(path.with_suffix('.pt'),weights_only=True,map_location='cpu'))
            model.eval().cuda()
            logits=model.encode_user(uid,feats,tags)@model.encode_item(item,None).T/.1
            std=float(logits.std(dim=1).mean())
            for weight in (.125,.25,.5,None):
                scores=logits if weight is None else logits+prior/weight
                hot=fast[scores.masked_fill(mask,-torch.inf).topk(100,dim=1).indices.cpu().numpy()]
                if weight==.25:
                    with np.load(path) as f:
                        np.testing.assert_array_equal(f['hot'],hot)
                z=score([rule,hot],off,truth,3)
                key=mode+'_'+str(weight)
                result[key]=result.get(key,0)+np.r_[z[:,:3].mean(0),std]/len(SEEDS)
    return {k:a.tolist() for k,a in result.items()}


if __name__=='__main__':
    if torch.cuda.mem_get_info()[0]<4*2**30:
        raise RuntimeError('insufficient inference headroom')
    torch.cuda.set_per_process_memory_fraction(.12)
    recent=deque(maxlen=7)
    x,_=features()
    history=[np.empty(0,np.int32) for _ in range(N)]
    daily={}
    for d in range(FIRST,max(DAYS)+1):
        if d in DAYS:
            daily[d]=evaluate_day(d,x,recent,history)
            print(d,flush=True)
        if d<max(DAYS):
            _,_,past=update(d,history)
            recent.append(past)
    mean={w:{k:np.mean([daily[d][k] for d in dates],0).tolist() for k in daily[dates[0]]} for w,dates in WINDOWS.items()}
    (ROOT/'tower_weights.json').write_text(json.dumps(dict(daily=daily,summary=mean),indent=2,allow_nan=False))
