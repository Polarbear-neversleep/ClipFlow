"""Single-stream inference for P8 lite models. Cache scoped to model+user+history+as-of."""
import torch
from torch.nn import functional as F
from clipflow.ranking.fine.hyformer import HEADS,mix

def split(x):
    return x.reshape(len(x),-1,HEADS,x.size(-1)//HEADS).transpose(1,2)

class Fast:
    def __init__(self,model):
        self.model=model.eval()
        self.m=getattr(model,'base',model)
        assert self.m.mode=='single' and all(not list(layer.encoder.parameters()) for layer in self.m.layers)

    @torch.no_grad()
    def prepare(self,u,h,t):
        m=self.m
        n=m.lengths[0]
        items,age=h[:,:n],t[:,:n]
        valid=items[...,0]!=0
        bins=(1+torch.log2(age.float().clamp_min(1)).long()).clamp_max(23)
        z=m.history_token(items,bins,0)*valid[...,None]
        mean=z.sum(1)/valid.sum(1,keepdim=True).clamp_min(1)
        present=valid.any(1)
        safe=(valid|~present[:,None])[:,None,None,:]
        mask=m.time_bias(age,valid).masked_fill(~safe,-torch.inf) if hasattr(m,'time_bias') else safe
        kv=[tuple(split(v) for v in layer.kv(z).chunk(2,-1)) for layer in m.layers]
        return u,m.person(u),mean,present,mask,kv

    @torch.no_grad()
    def score(self,cache,i,x):
        m=self.m
        u,person,mean,present,mask,kv=cache
        fields=torch.stack([person[:,None].expand(-1,i.shape[1],-1),m.encode(i),m.heat(x[...,:7]),m.match(x[...,7:])],2)
        # Slots 2..5 are masked before every boost, so their generator outputs are dead.
        inputs=torch.cat([fields.flatten(2),mean[:,None].expand(-1,i.shape[1],-1)],-1)
        q=inputs[:,:,None].expand(-1,-1,2,-1)
        for op in m.generator:
            q=torch.einsum('...ti,tio->...to',q,op.w[:2])+op.b[:2] if hasattr(op,'w') else op(q)
        empty=q.new_zeros(len(q),q.shape[1],4,q.shape[-1])
        for layer,(k,v) in zip(m.layers,kv):
            z=F.scaled_dot_product_attention(split(layer.q(q)),k,v,attn_mask=mask)
            q=(q+layer.o(z.transpose(1,2).reshape_as(q)))*present[:,None,None,None]
            tokens=torch.cat([q,empty,fields],2)
            tokens=tokens+layer.boost(mix(layer.norm(tokens)))
            q,fields=tokens[:,:,:2],tokens[:,:,6:]
        result=m.head(tokens.flatten(2))
        return self.model.score(result,u,x) if hasattr(self.model,'base') else result.squeeze(-1)

    def __call__(self,u,i,h,x,t):
        return self.score(self.prepare(u,h,t),i,x)
