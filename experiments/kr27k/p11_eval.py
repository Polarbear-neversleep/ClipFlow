"""Select on April; no May evaluation until both seeds and all arms are locked."""
import sys,json,time
import numpy as np
import torch
from experiments.kr27k.p11 import (Q,SEEDS,VA,FIT,HOLD,ROUTES,ARMS,EXTRA,FAMILIES,ROUTE_ARMS,tag,digest,
                 slab,model,tensor,prepare,infer,setup,p,arrays,take,P7,HASH,STEPS,EPOCHS)
EVAL=['frozen','coarse','blend']+ARMS+EXTRA

def blend(first,second):
    def norm(z):
        return (z-z.mean(1,keepdims=True))/z.std(1,keepdims=True).clip(1e-6)
    return .5*(norm(first)+norm(second))

def lock():
    out={}
    for k in ROUTES:
        valid={}
        for arm in ARMS+EXTRA:
            rows=[]
            for s in SEEDS:
                name=tag(k,s,arm)
                v=json.loads((Q/f'{name}.json').read_text())
                assert v['fit']==FIT and v['val']==VA and v['steps']==STEPS*EPOCHS
                assert digest(Q/f'{name}.pt')==v['sha']
                if arm!='old':
                    assert v['inputs']==[digest(Q/f'{k}_{s}_{d}.npz') for d in FIT+VA]
                    rows.append(v['curve'])
            if rows:valid[arm]=np.mean(rows,(0,1)).tolist()
        def best(keys):return max(keys,key=lambda a:valid[a][2])
        out[k]=dict(valid=valid,full=best(FAMILIES),route=best(ROUTE_ARMS),winner=best(valid))
        print(k,out[k])
    out['pick']=max(ROUTES,key=lambda k:out[k]['valid'][out[k]['winner']][2])
    path=Q/'lock.json'
    if path.exists():assert out==json.loads(path.read_text())
    else:path.write_text(json.dumps(out,indent=2))
    return out

def params(k,s,arm):
    if arm=='frozen':
        path=P7/f'lite200_{s}_1.pt'
        assert digest(path)==HASH[SEEDS.index(s)]
    else:
        name=tag(k,s,arm)
        path=Q/f'{name}.pt'
        assert digest(path)==json.loads((Q/f'{name}.json').read_text())['sha']
    state,mu,sd=torch.load(path,map_location='cpu',weights_only=True)
    m=model(arm,s)
    m.load_state_dict(state)
    return m.cuda(),mu.numpy(),sd.numpy()

def evaluate(k,s,d):
    path=Q/f'result_{k}_{s}_{d}.json'
    if path.exists():return
    a=slab(k,s,d)
    y=a['y']
    src=a['source']
    outside=a['index']>=100
    def counts(mask):
        return dict(total=int(mask.sum()),outside=int((mask&outside).sum()),sources=np.bincount(src[mask],minlength=6).tolist())
    out=dict(pool=counts(y),arms={},n=len(y))
    paired=dict(u=a['u'])
    for arm in EVAL:
        if arm=='coarse':
            z=-a['extra'][...,1]
        elif arm=='blend':
            z=blend(frozen,a['extra'][...,0])
        else:
            m,mu,sd=params(k,s,arm)
            data=arrays(a,mu,sd) if arm=='frozen' else tensor(a,arm,mu,sd)[0]
            z=infer(m,prepare(data,arm))
            del m,data
            if arm=='frozen':frozen=z
        idx=np.argsort(-z,kind='stable')
        mat=p.metrics(y,a['size'],idx)
        paired[arm]=mat
        mask=np.zeros_like(y)
        np.put_along_axis(mask,idx[:,:10],True,1)
        hit=mask&y
        if arm=='frozen':ref=hit
        out['arms'][arm]=dict(metrics=mat.mean(0).tolist(),top1=float(take(y,idx[:,:1]).mean()),
                              top=counts(hit),gain=counts(hit&~ref),lost=counts(ref&~hit))
    print(k,s,d,out['arms']['frozen']['metrics'],time.ctime())
    np.savez(Q/f'pair_{k}_{s}_{d}.npz',**paired)
    path.write_text(json.dumps(out,indent=2,allow_nan=False))

if __name__=='__main__':
    if sys.argv[1]=='lock':lock()
    else:
        assert (Q/'lock.json').exists()
        lock()
        setup()
        s=int(sys.argv[1])
        for d in HOLD:
            for k in ROUTES:evaluate(k,s,d)
