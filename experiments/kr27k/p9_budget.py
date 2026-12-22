"""One-variable retrieval diagnostics only; never rerank or replace P5 artifacts."""
import json
import numpy as np
import torch
from clipflow.retrieval.two_tower import Variant,N,context,blocks
from clipflow.retrieval.popular import rank
from clipflow.evaluation.audit import Q,DAYS,replay,load_lock,LOCK,checkpoint,OUT,score,fresh_list,choose,GRID,P

class History:
    def prepare(self,d,users,history,x,times):
        self.h=context(history,x)[users]
        self.x=x
        self.history=history

    def run(self,s,cfg):
        d,seed=s.day,s.seed
        with np.load(OUT/f'cpu{d}.npz') as data:
            np.testing.assert_array_equal(data['users'],s.users)
            cf,tr=[fresh_list(data[k],s.heat) for k in ('cf','tr')]
        with np.load(P/f'{d}_{seed}.npz') as a:ref=a['pool']
        w=np.array(GRID)[choose(s.x,cfg['gates'][cfg['winner']])]
        _,anchor=s.pool('z',w)
        arms={'no_extra':anchor}
        def append(base,items,q):
            return score([base,*items],s.off,s.truth,1,q,True)[1]
        for q in [1,5,10,20]:
            arms[f'pair{q}']=append(anchor,[cf,tr],q)
        for k,r in [('cf',cf),('tr',tr)]:
            arms[k]=append(anchor,[r],5)
        np.testing.assert_array_equal(arms['pair5'],ref)
        # Only score additional IDs. Keep normalization, gate action, existing logits and author slots fixed.
        catalog=rank(s.heat,10000)
        np.testing.assert_array_equal(catalog[:2000],s.fast)
        extra=catalog[2000:]
        model=Variant('base')
        model.user=torch.nn.Embedding(N,24)
        model.load_state_dict(torch.load(checkpoint(d,seed),map_location='cpu',weights_only=True))
        model.cuda().eval()
        gpu=lambda x:torch.as_tensor(x,device='cuda')
        key=model.encode_item(gpu(self.x[extra]),None)
        queries=model.encode_user(gpu(s.users),gpu(self.h),None)
        scale=gpu(w.astype('f'))[:,None]*s.ratio
        original=(s.tower+s.prior/scale).masked_fill(s.mask,-torch.inf)
        selected={5000:[],10000:[]}
        freq=np.rint(100*self.h[:,:128]**2)
        for j,(a,b) in enumerate(blocks(self.history,s.users,extra)):
            sl=slice(j*64,(j+1)*64)
            p=np.log(s.heat[extra]*(1+freq[sl][:,self.x[extra,0]]/10))
            ext=queries[sl]@key.T/.1+gpu(p.astype('f'))/scale[sl]
            ext[a.cuda(),b.cuda()]=-torch.inf
            all_z=torch.cat([original[sl],ext],1)
            for n in selected:
                selected[n].append(catalog[all_z[:,:n].topk(100,1).indices.cpu().numpy()])
        for n,rows in selected.items():
            _,base=score([s.rule,np.concatenate(rows)],s.off,s.truth,3,emit=True)
            arms[str(n)]=append(base,[cf,tr],5)
        report={}
        for name,items in arms.items():
            assert (np.diff(np.sort(items,axis=1),axis=1)>0).all()
            a=score([ref,items],s.off,s.truth)
            b=score([items,ref],s.off,s.truth)
            assert (a[:,3]-b[:,3]==a[:,4]-b[:,4]).all()
            delta=a[:,0]-b[:,0]
            report[name]=dict(metrics=a[:,:3].mean(0).tolist(),hits=int(a[:,3].sum()),gain=int(a[:,4].sum()),
                              lost=int(b[:,4].sum()),lists=int(a[:,8].sum()),up=int((delta>0).sum()),down=int((delta<0).sum()))
        return report

if __name__=='__main__':
    cfg=load_lock(LOCK)
    builder=History()
    results={}
    torch.cuda.set_per_process_memory_fraction(.22)
    with torch.inference_mode():
        for s in replay(DAYS,checkpoint,builder.prepare):
            rows=builder.run(s,cfg)
            results[f'{s.day}_{s.seed}']=rows
            print(s.day,s.seed,{k:v['hits'] for k,v in rows.items()})
    (Q/'budget.json').write_text(json.dumps(results,indent=2,allow_nan=False))
