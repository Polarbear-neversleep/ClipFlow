"""Interleaved isolated-process microbench on shared GPU, resident real training inputs."""
import json,sys
import numpy as np
import torch
from clipflow.ranking.fine.lightweight import R,P,TR,ARMS,build,tag,adapt,arrays,depth,loss,aux_loss,p,setup
from experiments.kr27k.p6_eval import wait_until

def removed_macs(n,d=40):
    # QKVO and width-2D FFN plus score and value matmuls; two layers, two padded slots.
    return 2*sum(8*t*d*d+2*t*t*d for t in [n,1,1])

def time_steps(step,order,count):
    all_ms={k:[] for k in order}
    peaks={k:[] for k in order}
    rng=np.random.default_rng(42)
    for j in range(count+6):
        for key in rng.permutation(order).tolist():
            begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base=torch.cuda.memory_allocated()
            begin.record()
            step[key]()
            end.record()
            end.synchronize()
            if j>=6:
                all_ms[key].append(begin.elapsed_time(end))
                peaks[key].append((torch.cuda.max_memory_allocated()-base)/2**20)
    return {k:dict(p50=float(np.median(a)),p95=float(np.quantile(a,.95)),temp_MiB=max(peaks[k]),samples=a)
            for k,a in all_ms.items()}

def training_step(m,data,likes):
    opt=torch.optim.AdamW(m.parameters(),lr=.0003,fused=True)
    cache=[]
    if hasattr(m,'like'):m.head[-1].register_forward_pre_hook(lambda mod,args:cache.append(args[0]))
    def step():
        *inputs,y=data
        opt.zero_grad(set_to_none=True)
        value=loss(m(*inputs),y,'base')
        if hasattr(m,'like'):value=value+.1*aux_loss(m.like(cache.pop()).squeeze(-1),likes)
        value.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),5.)
        opt.step()
    return step

def main():
    wait_until(lambda:(R/'selected.json').exists())
    setup()
    s=42
    raw=p.load(TR[0],s)
    rows=np.flatnonzero(raw['y'].any(1))[:128]
    likes=torch.tensor(np.load(P/'revive'/f'label{TR[0]}_{s}.npy')[rows,:,1],dtype=torch.float32,device='cuda')
    raw={k:v[rows] for k,v in raw.items()}
    models={}
    data={}
    for name in ARMS:
        model=build(name,s)
        f=tag(name,s)
        state,mu,sd=torch.load(f.parent/f'{f.name}_1.pt',weights_only=True,map_location='cpu')
        model.load_state_dict(state)
        models[name]=model
        data[name]=[v.cuda() for v in adapt(arrays(raw,mu.numpy(),sd.numpy()),'hy',f'slow{depth(name)}')]
    results=dict(device=torch.cuda.get_device_name(),removed_macs={n:removed_macs(n) for n in [100,200]},
                 likes=int(likes.sum()),params={k:sum(v.numel() for v in m.parameters()) for k,m in models.items()})
    # No auxiliary head is called at inference. Benchmark one instance per graph.
    with torch.no_grad():
        for size in (1,128):
            steps={}
            for k,m in models.items():
                if 'like' in k:continue
                m.eval()
                x=[v[:size] for v in data[k][:-1]]
                steps[k]=lambda m=m,x=x:m(*x)
            results[f'infer{size}']=time_steps(steps,list(steps),60)
            print('inference',size)
    trainers={k:training_step(m.train(),data[k],likes) for k,m in models.items()}
    results['train128']=time_steps(trainers,list(trainers),40)
    out='cost.json' if len(sys.argv)==1 else f'cost{int(sys.argv[1])}.json'
    (R/out).write_text(json.dumps(results,indent=2,allow_nan=False))
    print('done cost')

if __name__=='__main__':main()
