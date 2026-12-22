"""Measure training-step envelopes with replay tensors, never save probe weights."""
import time,json,torch
from experiments.kr1k.p3j import EventFormer,convert
from experiments.kr1k.p3h import data,dates
from experiments.kr1k.p3d import loss
from clipflow.ranking.fine.rankers import Rank
from pathlib import Path

def bench(name,model,batch):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model.person=torch.nn.Embedding(27285,model.person.embedding_dim)
    model.cuda()
    opt=torch.optim.AdamW(model.parameters(),fused=True)
    def step():
        u,i,h,x,t,y=[z.cuda() for z in batch]
        opt.zero_grad(set_to_none=True)
        v=loss(model(u,i,h,x,t),y)
        v.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        opt.step()
    for _ in range(10):
        step()
    times=[]
    torch.cuda.synchronize()
    for j in range(4):
        start=time.perf_counter()
        for _ in range(50):
            step()
        torch.cuda.synchronize()
        times.append((time.perf_counter()-start)/50)
    return dict(seconds=times,peak_mib=torch.cuda.max_memory_allocated()/2**20,reserved_mib=torch.cuda.max_memory_reserved()/2**20)

if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.28)
    torch.set_float32_matmul_precision('high')
    torch.manual_seed(42)
    raw=data('may',42,False)[0]
    events=[z[:128].cpu() for z in convert(raw,dates('may',14),42,'bits')]
    short=[z[:128,:200].cpu() if j in (2,4) else z[:128].cpu() for j,z in enumerate(raw)]
    del raw
    result={}
    for name in ('hy','din','long'):
        m=EventFormer('bits') if name=='hy' else Rank(name,64 if name=='din' else 60,4,2)
        result[name]=bench(name,m,events if name=='hy' else short)
        print(name,result[name],flush=True)
        del m
    Path('runs/p4_probe.json').write_text(json.dumps(result,indent=2))
