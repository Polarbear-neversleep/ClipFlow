"""Score entrants only. Retained items reuse exact P7 scores; probe CPU vs archived logits."""
import sys,time,json
import numpy as np
import torch
from clipflow.ranking.coarse.candidates import R,K,HOLD,SEEDS,digest,load,score,M
from clipflow.evaluation.audit import P7,HASH,Q
from experiments.kr27k.p5_eval import attribution,SOURCES
from clipflow.ranking.fine.baseline import metrics,N
from clipflow.ranking.fine.selection import Hybrid,Bypass,arrays,adapt
from clipflow.inference.cache import Fast

CPU='--cpu' in sys.argv
TAIL='--tail100' in sys.argv
assert not TAIL or CPU
TAG='tail_' if TAIL else ('cpu_' if CPU else '')

def model(s):
    file=P7/f'lite200_{s}_1.pt'
    assert digest(file)==HASH[SEEDS.index(s)]
    state,mu,sd=torch.load(file,map_location='cpu',weights_only=True)
    m=Hybrid(200,'base')
    for layer in m.layers:layer.encoder=Bypass()
    m.load_state_dict(state)
    return Fast(m),mu.numpy(),sd.numpy()

def take(x,idx):
    return x[np.arange(len(x))[:,None],idx]

def select(z,keep):
    z=z.copy()
    z[:,:keep]=np.inf
    return np.sort(np.argsort(-z,kind='stable')[:,:100],1)

@torch.inference_mode()
def rescore(a,b,needed,ref,frozen):
    fast,mu,sd=frozen
    u,i,h,x,t,_=adapt(arrays({**a,'i':b['i'],'x':b['x']},mu,sd),'hy','slow200')
    check=fast(u[:64],i[:64,:100],h[:64],x[:64,:100],t[:64]).numpy()
    err=np.abs(check-ref[:64]).max()
    print('probe',err,check.std(),flush=True)
    assert err<.05
    z=np.full(needed.shape,-np.inf,np.float32)
    z[:,:100]=ref
    needed[:,:100]=CPU
    order=needed.sum(1).argsort()
    for start in range(0,len(order),128):
        row=order[start:start+128]
        mask=needed[row]
        k=mask.sum(1).max()
        if not k:continue
        idx=(-mask.astype('i')).argsort(1)[:,:k]
        rr=row[:,None]
        val=fast(u[row],i[rr,idx],h[row],x[rr,idx],t[row]).numpy()
        valid=take(mask,idx)
        z[np.broadcast_to(rr,idx.shape)[valid],idx[valid]]=val[valid]
    return z,float(err)

def mismatch(b):
    pool,r=b['pool'],b['r']
    def restore(j):
        idx=np.argsort(r[:,:,j],kind='stable')[:,:100]
        return np.where(take(r[:,:,j],idx)<=100,take(pool,idx),-1)
    anchor=restore(6)
    # Recreate quota order without consulting any label.
    dummy=np.arange(len(pool)+1)
    _,mix=score([anchor,restore(4),restore(5)],dummy,dummy[:-1],1,5,True)
    return (mix!=pool[:,:100]).any(1)

def run(s,d,frozen):
    assert d in HOLD
    a=load(d,s)
    with np.load(R/f'{d}_{s}.npz') as f:b=dict(f)
    if TAIL:b['x'][:,100:,:2]=[100,.01]
    y,size,r=b['y'],b['size'],b['r']
    valid=b['pool']>=0
    old=np.broadcast_to(np.arange(100),(len(y),100))
    arms={'base':old}
    needed=np.zeros_like(y)
    for kind in ('tree','dcn'):
        z=np.load(R/f'{kind}_{s}_{d}.npy')
        np.testing.assert_array_equal(np.isfinite(z),valid)
        for k in (0,50):
            idx=select(z,k)
            arms[kind+str(k)]=idx
            np.put_along_axis(needed,idx,True,1)
    print(d,s,'new per list',needed[:,100:].sum(1).mean(),time.ctime())
    ref=np.load(P7/f'z_lite200_{s}_1_{d}.npy')
    z,err=rescore(a,b,needed,ref,frozen)
    hot,rule,c,t=[r[:,:,j]<=100 for j in range(4)]
    source=np.where(hot|((r[:,:,1]>90)&rule),np.where(rule,np.where(r[:,:,1]<=90,0,1),2),
                    2+c.astype(int)+2*t)
    source[:,:100]=attribution(a,d)
    bad=mismatch(b)
    audit=json.loads((Q/'audit.json').read_text())[f'{d}_{s}']
    out=dict(probe=err,diff=int(bad.sum()),union_delta=int(y.sum()-audit['stages']['union']['hits']),arms={})
    print('rebuilt',out)
    paired={'u':a['u']}
    out['max_abs']=float(np.abs(z[:,:100]-ref).max())
    for key,idx in arms.items():
        q=take(z,idx)
        assert np.isfinite(q).all()
        order=np.argsort(-q,kind='stable')
        m=metrics(take(y,idx),size,order)
        paired[key]=m
        masks=[]
        for positions in (idx,take(idx,order[:,:10])):
            hit=np.zeros_like(y)
            np.put_along_axis(hit,positions,True,1)
            masks.append(hit&y)
        if key=='base':
            base=masks
            np.testing.assert_allclose(m.mean(0),json.loads((P7/'fixed.json').read_text())['daily'][f'{d}_{s}']['lite200']['metrics'],atol=.0002 if CPU else 1e-10)
        def count(mask):return int(mask.sum())
        def flow(h,old):
            return dict(hits=count(h),gain=count(h&~old),lost=count(old&~h),outside=count(h[:,100:]),
                        sources=np.bincount(source[h],minlength=6).tolist(),
                        rescue=count(h.any(1)&~old.any(1)),regress=count(~h.any(1)&old.any(1)))
        out['arms'][key]=dict(metrics=m.mean(0).tolist(),matched=m[~bad].mean(0).tolist(),
                    swaps=count(idx>=100),hundred=flow(masks[0],base[0]),ten=flow(masks[1],base[1]))
    np.savez(R/f'{TAG}paired_{d}_{s}.npz',**paired)
    (R/f'{TAG}eval_{d}_{s}.json').write_text(json.dumps(out,indent=2))
    print(d,s,[(k,v['metrics']) for k,v in out['arms'].items()],time.ctime())

if __name__=='__main__':
    s=int(sys.argv[1])
    frozen=model(s)
    for d in HOLD:
        if not (R/f'{TAG}eval_{d}_{s}.json').exists():run(s,d,frozen)
