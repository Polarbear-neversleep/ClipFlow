"""Rerank P13 lists using metadata and midnight histories only."""
import json
import sys
import numpy as np
from clipflow.reranking.slates import CACHE, VA, HOLD, SEEDS, HOURS, P, metrics, take, N

GRID={'base':(0,0,0), 'author':(1,0,0)}
for penalty in (.02,.05,.1,.2,.4):
    GRID[f'mmr{penalty}']=(0,penalty,0)
    GRID[f'interest{penalty}']=(0,0,penalty)
    GRID[f'both{penalty}']=(1,penalty,penalty)
FIELDS='r100 r10 n10 repeat authors tags ild coverage unknown fresh top1 hits'.split()


def rerank(scores,authors,tags,interest,cap,penalty,bonus):
    rows=np.arange(len(scores))
    order=np.empty((len(rows),10),dtype=int)
    available=scores.copy()
    repeated=np.zeros_like(scores,bool)
    for position in range(10):
        value=available-penalty*repeated
        if bonus:
            value+=bonus*interest*(~repeated)
        choice=value.argmax(1)
        order[:,position]=choice
        selected=tags[rows,choice,None]
        repeated|=(tags==selected)&(selected>=0)
        if cap:
            creator=authors[rows,choice,None]
            same=(authors==creator)&(creator>=0)
            available[same]-=1e4
        available[rows,choice]=-np.inf
    return order


def diversity(authors,tags,preferences):
    left,right=np.triu_indices(10,1)
    known=(tags[:,left]>=0)&(tags[:,right]>=0)
    different=known&(tags[:,left]!=tags[:,right])
    ild=different.sum(1)/known.sum(1).clip(1)
    def distinct(values):
        ordered=np.sort(values,axis=1)
        return ((ordered>=0)&(np.diff(ordered,axis=1,prepend=-2)!=0)).sum(1)
    unique=distinct(authors)
    repeated=unique<(authors>=0).sum(1)
    ordered=np.sort(tags,axis=1)
    first=(ordered>=0)&(np.diff(ordered,axis=1,prepend=-2)!=0)
    coverage=(take(preferences,ordered.clip(min=0))*first).sum(1)
    return [repeated,unique,distinct(tags),ild,coverage,(tags<0).mean(1)]


def evaluate(data,author_table,tag_table,history,arms):
    authors=author_table[data['ids']].astype('i')
    tags=tag_table[data['ids']].astype('i')
    assert authors.min()>=0
    preferences=np.zeros((len(tags),128),'f')
    row,col=np.where(history>=2)
    np.add.at(preferences,(row,history[row,col]-2),1)
    preferences/=preferences.sum(1,keepdims=True).clip(1)
    interest=np.sqrt(take(preferences,tags.clip(min=0)))*(tags>=0)
    results={}
    for name in arms:
        if name=='base':
            order=np.broadcast_to(np.arange(10),(len(tags),10))
        else:
            order=rerank(data['scores'],authors,tags,interest,*GRID[name])
        assert (np.diff(np.sort(order,axis=1),axis=1)>0).all()
        relevant=take(data['hits'],order)
        quality=metrics(data['hits'],data['size'],order)
        variety=diversity(take(authors,order),take(tags,order),preferences)
        results[name]=np.column_stack([quality,*variety,(relevant&take(data['new'],order)).sum(1),
                                      relevant[:,0],relevant.sum(1)])
    return results


def run(stage):
    assert stage in ('select','replay')
    CACHE.mkdir(exist_ok=True)
    if stage=='select':
        days=VA
        arms=list(GRID)
    else:
        days=HOLD
        lock=json.loads((CACHE/'select.json').read_text())
        arms=lock['picks']
    author_table=np.load(CACHE/'author_id.npy',mmap_mode='r')
    tag_table=np.load(CACHE/'tag.npy',mmap_mode='r')
    total={name:np.zeros(len(FIELDS)) for name in arms}
    paired=np.zeros((N,len(arms),len(FIELDS)))
    counts=np.zeros(N)
    daily={}
    for day in days:
        for seed in SEEDS:
            with np.load(P/f'{day}_{seed}.npz') as source:
                users=source['u']
                history=source['h'][:,:,0]
            for hour in HOURS:
                key=f'{day}_{seed}_{hour}'
                with np.load(CACHE/f'{key}.npz') as file:
                    data=dict(file)
                active=data['user']
                rows=np.searchsorted(users,active)
                np.testing.assert_array_equal(users[rows],active)
                values=evaluate(data,author_table,tag_table,history[rows],arms)
                counts[active]+=1
                daily[key]={'n':len(active)}
                for column,name in enumerate(arms):
                    total[name]+=values[name].sum(0)
                    paired[active,column]+=values[name]-values['base']
                    daily[key][name]=values[name].mean(0).tolist()
            print('done',day,seed)
    summary={}
    for name,values in total.items():
        summary[name]=dict(zip(FIELDS,(values/counts.sum()).tolist()))
        for field in ('fresh','hits'):
            summary[name][field]=values[FIELDS.index(field)]/len(SEEDS)
        print(name,np.round((values/counts.sum())[:8],7))
    result=dict(fields=FIELDS,summary=summary,daily=daily)
    if stage=='select':
        ref=summary['base']
        def allowed(row):
            return all(row[key]>=.995*ref[key] for key in ('n10','r10','coverage','fresh'))
        def utility(name):
            row=summary[name]
            return row['ild']+row['coverage']-.1*row['repeat']
        picks=['base','author']
        for kind in ('mmr','interest','both'):
            options=[name for name in arms if name.startswith(kind)]
            feasible=[name for name in options if allowed(summary[name])]
            picks.append(max(feasible,key=utility) if feasible else options[0])
        result['picks']=picks
        result['winner']=max([name for name in picks if allowed(summary[name])],key=utility)
        print('selected',picks,result['winner'])
    else:
        result['winner']=lock['winner']
        rng=np.random.default_rng(20261218)
        samples=[]
        for _ in range(20):
            weights=rng.poisson(1.,(100,N)).astype(float)
            samples.append((weights@paired.reshape(N,-1))/(weights@counts)[:,None])
        limits=np.quantile(np.concatenate(samples),[.025,.975],axis=0).reshape(2,len(arms),-1)
        result['ci']={name:dict(zip(FIELDS,limits[:,idx].T.tolist())) for idx,name in enumerate(arms)}
    path=CACHE/f'{stage}.json'
    if path.exists():assert result==json.loads(path.read_text())
    else:path.write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':run(sys.argv[1])
