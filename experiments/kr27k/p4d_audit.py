"""Post-lock diagnostics, no refit. Permute weights within each day and seed."""
import sys,json
import numpy as np
import torch
from clipflow.retrieval.gate import replay,TEST,DIR,GRID,choose,score,N
from experiments.kr27k.p4d_eval import load_lock,apply
from experiments.kr27k.p4_negative_eval import metrics


def run(digest):
    lock=load_lock(digest)
    original=json.loads((DIR/'independent.json').read_text())
    assert original['hash']==digest
    gate=lock['gates'][lock['winner']]
    assert lock['winner'].startswith('z_gate')
    daily={}
    data={}
    for slate in replay(TEST):
        d,s=slate.day,slate.seed
        w=np.array(GRID)[choose(slate.x,gate)]
        effective=w*slate.ratio.cpu().numpy().ravel()
        selected=slate.pool('z',w)[1]
        with np.load(DIR/f'pool_{d}_{s}.npz') as f:
            np.testing.assert_array_equal(selected,f['anchor'])
        rng=np.random.default_rng(d+s)
        others={k:apply(slate,lock['best'][k],lock)[0] for k in ('raw','raw_gate')}
        permutation=rng.permutation(len(w))
        others['shuffle_grid']=slate.pool('z',w[permutation])[1]
        others['shuffle_effective']=slate.pool('raw',effective[permutation])[1]
        entry={}
        diff=[]
        for name,pool in others.items():
            ref=score([pool,pool],slate.off,slate.truth)
            z=score([pool,selected],slate.off,slate.truth)
            entry[name]=dict(control=ref[:,:3].mean(0).tolist(),vs=metrics(z,ref))
            diff.append(z[:,:3]-ref[:,:3])
        groups={}
        for i,k in [(0,'history'),(2,'tag_peak'),(6,'tower_sd')]:
            q=np.argsort(slate.x[:,i],kind='stable')
            groups[k]=[float(effective[g].mean()) for g in np.array_split(q,4)]
        entry['weights']=groups
        daily.setdefault(d,{})[s]=entry
        data.setdefault(d,[slate.users,0])[1]+=np.stack(diff,axis=1)/2
    rng=np.random.default_rng(2026)
    blocks=[]
    for _ in range(10):
        count=rng.multinomial(N,np.full(N,1/N),size=150).astype(np.float32)
        b=0
        for u,x in data.values():
            weights=count[:,u]
            weights/=weights.sum(1,keepdims=True)
            b+=(weights@x.reshape(len(u),-1).astype(np.float32))/len(TEST)
        blocks.append(b.reshape(len(count),len(others),3))
    ci=dict(zip(others,np.quantile(np.concatenate(blocks),[.025,.975],axis=0).transpose(1,2,0).tolist()))
    (DIR/'diagnostics.json').write_text(json.dumps(dict(daily=daily,ci=ci,hash=digest),indent=2,allow_nan=False))

if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.24)
    with torch.inference_mode():
        run(sys.argv[1])
