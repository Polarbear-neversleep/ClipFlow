"""Score incremental proposals with the locked DCNv2 and P7 ranker."""
import json
import sys
import numpy as np
import torch
from clipflow.retrieval.intraday import OUT,DAYS,HOURS,MS,OFFSET,HOUR,M,P
from clipflow.retrieval.two_tower import Variant,features,N
from clipflow.data.slates import checkpoint,encode
from clipflow.ranking.fine.baseline import load
from clipflow.ranking.coarse.dcnv2 import DCN,R,digest
from experiments.kr27k.p11_eval import params,setup,SEEDS
from clipflow.inference.cache import Fast
from experiments.kr27k.p9_history import member

CHANNELS=('hot','fresh','rising')
LIMIT=20


def scores_for_items(data,ids,stats,interest,affinity,static):
    item=encode(static,ids)
    history=data['h']
    exp,views,short,heat=stats.transpose(2,0,1)
    def count(field,length):
        return (item[:,:,field,None]==history[:,None,:length,field]).sum(2)
    prior=np.log(heat*(1+interest/10))
    fields=[90,1/90,np.log1p(heat),np.log1p(exp),np.log1p(views),np.log1p(short),
            (views+1)/(exp+5),(short+1)/(views+4),True,prior,affinity,False,False,False,True,False,
            data['x'][:,0:1,16],data['x'][:,0:1,17],count(0,200),count(0,10),count(1,200),
            item[:,:,0]==history[:,0:1,0],item[:,:,1]==history[:,0:1,1]]
    fine=np.stack(np.broadcast_arrays(*fields),-1,dtype='f')
    coarse=np.full((*ids.shape,30),101,dtype='f')
    coarse[:,:,:23]=fine
    coarse[:,:,0]=101
    coarse[:,:,1]=0
    return item,fine,coarse


def choose_items(catalog,users,original,query,tower,history,static):
    ids=catalog['ids']
    exposure=catalog['values']
    keys=tower.encode_item(torch.as_tensor(static[ids],device='cuda'),None)
    affinity=(query@keys.T/.1).cpu().numpy()
    freq=np.rint(100*history[:,:128]**2)
    interest=freq[:,static[ids,0]]
    prior=np.log(exposure[:,3]*(1+interest/10))
    score=prior+.25*affinity
    blocked=np.zeros_like(score,bool)
    codes=catalog['blocked']
    mapping=np.full(N,-1,'i')
    mapping[users]=np.arange(len(users))
    rows=mapping[codes//M]
    cols=np.searchsorted(ids,codes%M).clip(max=len(ids)-1)
    valid=(rows>=0)&(ids[cols]==codes%M)
    blocked[rows[valid],cols[valid]]=True
    for start in range(0,len(users),2048):
        batch=original[start:start+2048]
        index=np.searchsorted(ids,batch).clip(max=len(ids)-1)
        row,col=np.where(ids[index]==batch)
        blocked[start+row,index[row,col]]=True
    score[blocked]=-np.inf
    picks=[]
    for channel in CHANNELS:
        positions=np.searchsorted(ids,catalog[channel])
        values=score[:,positions]
        best=np.argsort(-values,kind='stable')[:,:LIMIT]
        assert np.isfinite(np.take_along_axis(values,best,1)).all()
        picks.append(positions[best])
    index=np.concatenate(picks,1)
    return ids[index],exposure[index],np.take_along_axis(interest,index,1),np.take_along_axis(affinity,index,1)


@torch.inference_mode()
def run(seed,days=DAYS,loader=load,tower_path=checkpoint):
    assert days==DAYS or days==[19118,19119,19120]
    assert seed in SEEDS
    setup()
    static,_=features()
    lock=json.loads((R/'dcn_lock.json').read_text())
    path=R/f'dcn_{seed}_3.model'
    assert digest(path)==lock['hashes'][SEEDS.index(seed)]
    state,mean,scale=torch.load(path,weights_only=True,map_location='cpu')
    dcn=DCN(30)
    dcn.load_state_dict(state)
    dcn.cuda().eval()
    model,mu,sd=params('dcn',seed,'frozen')
    fast=Fast(model)
    for day in days:
        data=loader(day,seed)
        users=data['u']
        with np.load(R/f'{day}_{seed}.npz') as base:
            original=base['pool']
        tower=Variant('base')
        tower.user=torch.nn.Embedding(N,24)
        file=tower_path(day,seed)
        if day in DAYS:
            assert digest(file)==json.loads((P/'audit.json').read_text())['days'][f'{day}_{seed}']['checkpoint']
        tower.load_state_dict(torch.load(file,weights_only=True,map_location='cpu'))
        tower.cuda().eval()
        history=np.zeros((len(users),136),'f')
        for field,offset in [(0,0),(1,128)]:
            row,col=np.where(data['h'][:,:100,field]>0)
            np.add.at(history,(row,data['h'][row,col,field]-1+offset),1)
        history=np.sqrt(history/100)
        gpu=lambda values:torch.as_tensor(values,device='cuda')
        query=tower.encode_user(gpu(users),gpu(history),None)
        for hour in HOURS[1:]:
            path=OUT/f'extra{day}_{hour}_{seed}.npz'
            if path.exists():continue
            with np.load(OUT/f'cat{day}_{hour}.npz') as file:
                catalog=dict(file)
            assert catalog['cut']==day*MS-OFFSET+(hour-1)*HOUR
            ids,stats,interest,affinity=choose_items(catalog,users,original,query,tower,history,static)
            assert not member(users.astype('int64')[:,None]*M+ids,catalog['blocked']).any()
            coarse_scores=[]
            fine_scores=[]
            for start in range(0,len(users),256):
                part=slice(start,start+256)
                batch={key:data[key][part] for key in ['h','x']}
                item,fine,coarse=scores_for_items(batch,ids[part],stats[part],interest[part],affinity[part],static)
                coarse_scores.append(dcn(((gpu(coarse)-gpu(mean))/gpu(scale)).clamp(-6,6)).cpu().numpy())
                fine_scores.append(fast(gpu(users[part]),gpu(item.astype('i')),gpu(batch['h'].astype('i')),
                                        gpu(((fine-mu)/sd).clip(-8,8)),gpu(data['age'][part])).cpu().numpy())
            coarse=np.concatenate(coarse_scores)
            fine=np.concatenate(fine_scores)
            assert np.isfinite(coarse).all() and np.isfinite(fine).all()
            np.savez(path,ids=ids.astype('i'),coarse=coarse,fine=fine)
            print(path,coarse.mean(),fine.mean())


if __name__=='__main__':run(int(sys.argv[1]))
