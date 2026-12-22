"""Controlled changes around fixed-budget runs; no tuning on outer labels."""
import torch
import experiments.kr1k.p3c as p
import numpy as np

def verify(stage,w,s,pack):
    _,val,_,_,_=pack
    for k in ('one','long'):
        prefix=p.C/f'{stage}_{w}_{s}_{k}_0'
        ck=torch.load(prefix.with_suffix('.pt'),map_location='cpu',weights_only=True)
        d,heads,layers,n,lr,timed,merge=ck['config']
        m=p.Rank(k,d,heads,layers,merge if k=='long' else 1).cuda()
        m.load_state_dict(ck['state'])
        m.eval()
        with torch.inference_mode():
            scores=[]
            for u,i,h,x,age in zip(*(t.split(128) for t in val[:-1])):
                scores.append(m(u,i,h[:,:n],x,age[:,:n]*timed))
            score=torch.cat(scores).cpu().numpy()
        prev=np.load(prefix.with_suffix('.npz'))['scores']
        np.testing.assert_allclose(prev,score,atol=1e-5,rtol=1e-5)
        np.testing.assert_array_equal(np.argsort(-prev,kind='stable')[:,:10],np.argsort(-score,kind='stable')[:,:10])
        print('verified',prefix.name,np.abs(prev-score).max(),flush=True)

if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.20)
    torch.set_float32_matmul_precision('high')
    for w in p.TRAIN:
        for s in p.SEEDS:
            pack=p.packs(w,s,False)
            if 'time' in p.sys.argv:
                for stage in ('abs','rel'):
                    path=p.C/f'{stage}_{w}_{s}_hstu_0.json'
                    if not path.exists():
                        p.run(pack,'hstu',(60,4,2,50,.001,1,1),5,s,path,False,
                              absolute=stage=='abs',relative=stage=='rel')
                continue
            if 'verify' in p.sys.argv:
                verify('refit',w,s,pack)
                continue
            verify('fixed',w,s,pack)
            for stage,bs,timed in [('noage',128,0),('small',32,0),('timed',32,1)]:
                p.BATCH=bs
                for k,d in p.KINDS.items():
                    path=p.C/f'{stage}_{w}_{s}_{k}_0.json'
                    if not path.exists():
                        p.run(pack,k,(d,4,2,50,.001,timed,1),5,s,path,False)
