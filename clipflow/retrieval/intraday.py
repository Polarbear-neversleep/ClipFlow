"""Shanghai six-hour replay. A first long view belongs to one interval only."""
import numpy as np
from clipflow.data.slates import MS, OFFSET, M, P, read
from experiments.kr27k.p9_history import unique_targets, HOUR
from clipflow.data.partition import FIRST
from clipflow.retrieval.sparse import positive
from clipflow.retrieval.popular import rank
from clipflow.ranking.fine.selection import VA, HOLD

OUT=P/'p13'
DAYS=VA+HOLD
assert DAYS==list(range(19110,19117))
HOURS=(0,6,12,18)
WIDTH=300


def slot(times,start):
    hours=(times-start)//HOUR
    assert ((hours>=0)&(hours<24)).all()
    return hours//6*6


def recent(cut,times):
    return (times>=cut-24*HOUR)&(times<cut)


def make_catalog(day,hour,prior,week,video,times,labels):
    cut=day*MS-OFFSET+(hour-1)*HOUR
    active=recent(cut,times)
    positions=np.flatnonzero(active)
    assert times[positions].max()<cut
    views=positions[labels[positions]==1]
    exposures=np.bincount(video[positions],minlength=M)
    positives=np.bincount(video[views],minlength=M)
    latest=views[times[views]>=cut-6*HOUR]
    short=np.bincount(video[latest],minlength=M)
    window=np.flatnonzero((times<cut)&(labels==1))
    decay=np.exp2((times[window]-cut)/(3*HOUR))
    heat=np.bincount(video[window],weights=decay,minlength=M)
    heat+=week*np.exp2(-(hour-1)/3)
    valid=short>=3
    fresh=rank(heat*valid*(~prior),WIDTH)
    momentum=(short+1)/((positives-short)/3+3)
    rising=rank(heat*valid*prior*np.minimum(momentum,5)*(momentum>1),WIDTH)
    hot=rank(heat,WIDTH)
    ids=np.unique(np.concatenate([hot,fresh,rising]))
    values=np.stack([exposures[ids],positives[ids],short[ids],heat[ids]],1)
    return dict(ids=ids,values=values,hot=hot,fresh=fresh,rising=rising,cut=cut)


def build(days=DAYS):
    assert days==DAYS or days==[19118,19119,19120]
    OUT.mkdir(exist_ok=True)
    prior=np.zeros(M,bool)
    seen=None
    chunks=[]
    for day in range(FIRST,max(days)+1):
        users,video,times,labels=read(day)
        if day in days:
            if seen is None:
                seen=np.unique(np.concatenate(chunks))
                chunks.clear()
            start=day*MS-OFFSET
            truth,first,_=unique_targets(users,video,times,labels)
            period=slot(first,start)
            np.savez(OUT/f'labels{day}.npz',truth=truth,period=period,new=~prior[truth%M])
            if day in HOLD:
                with np.load(P/'p9'/f'history{day}.npz') as audit:
                    np.testing.assert_array_equal(truth,audit['truth'])
                    np.testing.assert_array_equal(period,audit['hour']//6*6)
                    np.testing.assert_array_equal(prior[truth%M],audit['prior'])
            _,prev,stamp,feedback=read(day-1)
            joined=[np.concatenate(pair) for pair in ((prev,video),(stamp,times),(feedback,labels))]
            week=np.zeros(M)
            for back in range(2,7):
                _,old,at=positive(day-back)
                np.add.at(week,old,np.exp2((at-start)/(3*HOUR)))
            oldest,oldtime=positive(day-7)[1:]
            for hour in HOURS[1:]:
                if (OUT/f'cat{day}_{hour}.npz').exists():continue
                keep=oldtime>=start-7*MS+(hour-1)*HOUR
                heat=week.copy()
                np.add.at(heat,oldest[keep],np.exp2((oldtime[keep]-start)/(3*HOUR)))
                data=make_catalog(day,hour,prior,heat,*joined)
                cutoff=int(data['cut'])
                candidates=data['ids']
                lookup=np.zeros(M,bool)
                lookup[candidates]=True
                eligible=lookup[seen%M]
                blocked=seen[eligible]
                mask=(times<cutoff)&(labels==1)
                blocked=np.union1d(blocked,users[mask]*M+video[mask])
                np.savez(OUT/f'cat{day}_{hour}.npz',blocked=blocked,**data)
                print(day,hour,len(candidates),len(blocked))
            seen=np.union1d(seen,truth)
        else:
            chunks.append(users[labels==1]*M+video[labels==1])
        prior[video]=True


if __name__=='__main__':build()
