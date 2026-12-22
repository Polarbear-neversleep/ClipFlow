"""Frozen end-to-end accounting, stage losses and diagnostic bounds (no training)."""
import json,hashlib
from pathlib import Path
import numpy as np
import torch
from experiments.kr27k.p9_history import Q,DAYS,member
from clipflow.data.slates import replay,P,ROOT,OUT,SEEDS,LOCK,load_lock,checkpoint,M,fresh_list,score
from clipflow.retrieval.gate import GRID,choose
from clipflow.ranking.fine.baseline import load,metrics,DISCOUNT
from experiments.kr27k.p5r_eval import measure,attribution
from clipflow.ranking.fine.lightweight import R as P7

HASH=['63e5a93964bcb565f7a8522501e2db82af6faad71ad1a26df777cb15c067aca9',
      'd4d31c09a9b0ecefe0527041b9e2a42b46e223a162f12b06b8be4a7186a65ce3']

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def freeze():
    assert SEEDS==(42,2026) and DAYS==tuple(range(19113,19117))
    cfg=load_lock(LOCK)
    assert cfg['winner']=='z_gate_0.1'
    lock=json.loads((P7/'lock.json').read_text())['lite200']
    assert lock['epoch']==2
    rows={}
    for j,s in enumerate(SEEDS):
        assert digest(P7/f'lite200_{s}_1.pt')==HASH[j]==lock['hashes'][j][1]
        for d in DAYS:
            a=P7/f'z_lite200_{s}_1_{d}.npy'
            assert digest(a)==digest(P/'p8'/f'z_lite200_{s}_1_{d}.npy')
            tower=digest(checkpoint(d,s))
            assert tower==json.loads((P/'audit.json').read_text())['days'][f'{d}_{s}']['checkpoint']
            rows[f'{d}_{s}']=dict(scores=digest(a),tower=tower,features=digest(P/f'{d}_{s}.npz'))
    Q.mkdir(exist_ok=True)
    (Q/'frozen.json').write_text(json.dumps(dict(gate=LOCK,lite200=HASH,epoch=2,artifacts=rows),indent=2))
    return cfg

def stage(count,size):
    assert np.all((0<=count)&(count<=size))
    ideal=DISCOUNT.cumsum()[size.clip(max=10)-1]
    best=np.r_[0,DISCOUNT.cumsum()][count.clip(max=10)]
    return dict(hits=int(count.sum()),recall=float((count/size).mean()),lists=int((count>0).sum()),
                cap10=int(count.clip(max=10).sum()),oracle_r=float((count.clip(max=10)/size).mean()),
                oracle_n=float((best/ideal).mean()))

def partition(prior,ever,week,repeat,union,pool,top):
    assert (ever<=prior).all() and (week<=ever).all() and (repeat<=ever).all()
    assert (union<=(week&~repeat)).all() and (pool<=union).all() and (top<=pool).all()
    rows=dict(unseen=~prior,never_long=prior&~ever,stale=ever&~week,
              repeat=week&repeat,miss=week&~repeat&~union,fusion=union&~pool,
              rank=pool&~top,hit=top)
    assert (np.stack(list(rows.values())).sum(0)==1).all()
    return rows

def run(s,cfg):
    d,seed=s.day,s.seed
    a=load(d,seed)
    pool,u,y,size=[a[k] for k in ('pool','u','y','size')]
    np.testing.assert_array_equal(u,s.users)
    np.testing.assert_array_equal(size,np.diff(s.off))
    with np.load(Q/f'history{d}.npz') as f:
        facts=dict(f)
    truth=facts['truth']
    np.testing.assert_array_equal(truth,np.repeat(u.astype(np.int64),size)*M+s.truth)
    starts=s.off[:-1]
    base=u.astype(np.int64)[:,None]*M
    def positive(items):
        return member(truth,np.sort((base+items)[items>=0]))
    def counts(mask):return np.add.reduceat(mask.astype(np.int64),starts)
    def st(mask):return stage(counts(mask),size)
    def num(mask):return int(mask.sum())
    with np.load(OUT/f'cpu{d}.npz') as f:
        np.testing.assert_array_equal(u,f['users'])
        cf,tr=f['cf'],f['tr']
    w=torch.as_tensor(np.array(GRID)[choose(s.x,cfg['gates'][cfg['winner']])],device='cuda',dtype=torch.float32)[:,None]
    logits=s.tower+s.prior/(w*s.ratio)
    hot=s.fast[logits.masked_fill_(s.mask,-torch.inf).topk(100,dim=1).indices.cpu().numpy()]
    _,anchor=score([s.rule,hot],s.off,s.truth,3,emit=True)
    _,mixed=score([anchor,fresh_list(cf,s.heat),fresh_list(tr,s.heat)],s.off,s.truth,1,5,True)
    np.testing.assert_array_equal(mixed,pool)
    z=np.load(P7/f'z_lite200_{seed}_1_{d}.npy')
    m,result=measure(z,a,attribution(a,d))
    np.testing.assert_allclose(m.mean(0),json.loads((P7/'fixed.json').read_text())['daily'][f'{d}_{seed}']['lite200']['metrics'])
    order=np.argsort(-z,kind='stable')
    ordered=np.take_along_axis(pool,order,1)
    sorted_y=np.take_along_axis(y,order,1)
    before=positive(pool[:,:10])
    top=positive(ordered[:,:10])
    final=positive(pool)
    np.testing.assert_array_equal(counts(final),y.sum(1))
    np.testing.assert_array_equal(counts(top),sorted_y[:,:10].sum(1))
    main,auth,c,t,anc=map(positive,[hot,s.rule[:,90:],cf,tr,anchor])
    union=main|auth|c|t
    eligible=facts['week']&~facts['repeat']
    hot2k=member(s.truth,np.sort(s.fast))&eligible
    assert (main<=hot2k).all() and (anc<=(main|auth)).all()
    masks=partition(facts['prior'],facts['ever'],facts['week'],facts['repeat'],union,final,top)
    stages={k:st(mask) for k,mask in dict(prior=facts['prior'],ever=facts['ever'],week=facts['week'],
            eligible=eligible,hot2000=hot2k,hot100=main,author_slots=auth,cf=c,tr=t,union=union,
            anchor=anc,final=final,before=before,top=top).items()}
    loss={k:st(mask) for k,mask in masks.items()}
    def delta(a,b):
        return dict(added=num(b&~a),dropped=num(a&~b),net=num(b)-num(a))
    flow=dict(author=delta(main,anc),supplement=delta(anc,final),ranking=delta(before,top))
    missing=masks['fusion']
    slices=dict(outside_hot=eligible&~hot2k,inside_hot_missing=hot2k&~union,
                outside_hot_recovered=union&~hot2k,outside_hot_final=final&~hot2k,
                outside_hot_top=top&~hot2k,cf_tr_missing=missing&(c|t)&~anc,
                missed_hot_only=missing&main&~(auth|c|t),cf_only=missing&c&~(main|auth|t),
                tr_only=missing&t&~(main|auth|c),both_only=missing&t&c&~(main|auth),
                unexposed_new_earlier=masks['unseen']&(facts['first']+2<=facts['hour']),
                repeat_all=facts['repeat'])
    band={}
    for lo,hi in [(0,1),(1,10),(10,20),(20,50),(50,100)]:
        band[f'{lo+1}-{hi}']=[num(y[:,lo:hi]),num(sorted_y[:,lo:hi])]
    union_len=np.concatenate([hot,s.rule[:,90:],cf,tr],1)
    uni=np.sort(union_len,1)
    lengths=(uni[:,0]>=0).astype(int)+((uni[:,1:]>=0)&(np.diff(uni,axis=1)!=0)).sum(1)
    assert (lengths>=100).all()
    # Additional correct top ten predictions that even a perfect reranker could make.
    by_user={}
    cover=counts(union)
    for k,mask in [('zero',~y.any(1)),('one',y.sum(1)==1),('many',y.sum(1)>1)]:
        by_user[k]=dict(users=num(mask),union_hit=num(mask&(cover>0)),hit10=num(mask&sorted_y[:,:10].any(1)),
                         positives=num(y[mask]),top=num(sorted_y[mask,:10]))
    return dict(users=len(u),truth=len(truth),exposures=int(facts['rows']),long_rows=int(facts['raw']),
        prior_items=int(facts['prior_items']),week_items=int(facts['week_items']),
        union_size=float(lengths.mean()),stages=stages,loss=loss,flow=flow,
        slices={k:num(v) for k,v in slices.items()},bands=band,by_user=by_user,
        before=metrics(y,size,np.broadcast_to(np.arange(100),y.shape)).mean(0).tolist(),rank=result)

if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.22)
    cfg=freeze()
    result={}
    with torch.inference_mode():
        for s in replay(DAYS,checkpoint):
            r=run(s,cfg)
            result[f'{s.day}_{s.seed}']=r
            print(s.day,s.seed,{k:v['hits'] for k,v in r['loss'].items()})
    (Q/'audit.json').write_text(json.dumps(result,indent=2,allow_nan=False))
