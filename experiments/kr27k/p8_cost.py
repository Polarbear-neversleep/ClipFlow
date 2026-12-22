"""Compare the locked endpoint with and without reusable history computations."""
import json,sys
import torch
import numpy as np
from experiments.kr27k.p8 import R,p,path,prep,model,setup,SEEDS,wait_until
from clipflow.data.slates import HOLD
from clipflow.inference.cache import Fast
from experiments.kr27k.p7_cost import time_steps
from experiments.kr27k.p5r_eval import measure,attribution

def size(obj):
    if isinstance(obj,torch.Tensor):return obj.numel()*obj.element_size()
    return sum(size(v) for v in obj)

@torch.no_grad()
def main():
    wait_until(lambda:(R/'selected.json').exists())
    setup()
    man=json.loads((R/'manifest.json').read_text())
    key=sys.argv[1] if len(sys.argv)>1 else man['locks']['task']['winner']
    report=dict(key=key,days={})
    for s in SEEDS:
        net=model(man['keys'][key]['config'],s)
        f=path(key,s)
        ck,mu,sd=torch.load(f.parent/f'{f.name}_1.pt',weights_only=True,map_location='cpu')
        net.load_state_dict(ck)
        fast=Fast(net)
        for d in HOLD:
            raw=p.load(d,s)
            data=prep(raw,mu.numpy(),sd.numpy())[:-1]
            ref=np.load(R/f'z_{key}_{s}_1_{d}.npy')
            result={}
            route=attribution(raw,d)
            for mode in ('fp32','bf16'):
                preds=[]
                with torch.autocast('cuda',dtype=torch.bfloat16,enabled=mode=='bf16'):
                    for j in range(0,len(ref),128):
                        inputs=[v[j:j+128].cuda() for v in data]
                        preds.append(fast(*inputs).float())
                z=torch.cat(preds).cpu().numpy()
                a,b=[np.argsort(-v,axis=1,kind='stable')[:,:10] for v in (ref,z)]
                _,score=measure(z,raw,route)
                result[mode]=dict(max_abs=float(abs(z-ref).max()),same_order=int((a==b).all(1).sum()),
                                  same_set=int((np.sort(a,1)==np.sort(b,1)).all(1).sum()),n=len(ref),score=score)
            print(d,s,result['fp32']['max_abs'],result['fp32']['same_set'])
            report['days'][f'{d}_{s}']=result
    for batch in (1,128):
        u,i,h,x,t=[a[:batch].cuda() for a in data]
        cache=fast.prepare(u,h,t)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            bcache=fast.prepare(u,h,t)
        def bscore():
            with torch.autocast('cuda',dtype=torch.bfloat16):
                return fast.score(bcache,i,x)
        steps=dict(base=lambda:net(u,i,h,x,t),fast=lambda:fast(u,i,h,x,t),
                   cached=lambda:fast.score(cache,i,x),bf16_cached=bscore)
        report[str(batch)]=dict(cache_per_user=size(cache)/batch,times=time_steps(steps,list(steps),90))
        print(batch,{k:v['p50'] for k,v in report[str(batch)]['times'].items()})
    target=f'cost_{key}.json' if len(sys.argv)>1 else 'cost.json'
    (R/target).write_text(json.dumps(report,indent=2,allow_nan=False))
if __name__=='__main__':main()
