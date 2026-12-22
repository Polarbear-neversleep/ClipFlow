"""P3c: candidate-independent scoring with a shared user history."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class Mixed(nn.Module):
    def __init__(self,d,out,mixed):
        super().__init__()
        self.common=nn.Linear(d,out)
        self.mixed=mixed
        if mixed:
            self.weights=nn.Parameter(torch.empty(3,d,out).uniform_(-d**-.5,d**-.5))
            self.bias=nn.Parameter(torch.zeros(3,out))

    def forward(self,x,fields):
        if fields and self.mixed:
            return torch.einsum('bcfd,fdo->bcfo',x,self.weights)+self.bias
        return self.common(x)


class Pyramid(nn.Module):
    def __init__(self,d,heads,mixed):
        super().__init__()
        self.h=heads
        self.qkv=Mixed(d,3*d,mixed)
        self.out=Mixed(d,d,mixed)
        self.up=Mixed(d,2*d,mixed)
        self.down=Mixed(2*d,d,mixed)
        self.pre=nn.LayerNorm(d)
        self.post=nn.LayerNorm(d)

    def finish(self,x,v,fields):
        x=x+self.out(v,fields)
        return x+self.down(F.silu(self.up(self.post(x),fields)),fields)

    def forward(self,h,x,valid,keep):
        b,c,f,d=x.shape
        n=h.size(1)
        def split(t):
            return t.reshape(b,-1,3,self.h,d//self.h).permute(2,0,3,1,4).unbind(0)
        q,k,v=split(self.qkv(self.pre(h),False))
        a,r,s=split(self.qkv(self.pre(x),True))
        # Only a candidate's own three fields can interact with its history.
        logits=(a@k.transpose(-1,-2)).masked_fill(~valid[:,None,None,:],-1e9)
        a,r,s=(u.unflatten(2,(c,f)) for u in (a,r,s))
        local=(a@r.transpose(-1,-2)).masked_fill(torch.ones(f,f,device=x.device,dtype=torch.bool).triu(1),-1e9)
        weights=(torch.cat([logits,local.flatten(2,3)],-1)/math.sqrt(d//self.h)).softmax(-1)
        agg=weights[...,:n]@v+(weights[...,n:].unflatten(2,(c,f))@s).flatten(2,3)
        x=self.finish(x,agg.transpose(1,2).reshape_as(x),True)
        if keep:
            causal=torch.ones(n,n,device=h.device,dtype=torch.bool).tril()[-keep:]
            # Padded queries are never used as keys. Give them a finite row
            # even on SDPA backends returning NaN for fully masked queries.
            mask=causal & (valid[:,None,None,:] | ~valid[:,None,-keep:,None])
            z=F.scaled_dot_product_attention(q[:,:,-keep:],k,v,attn_mask=mask)
            h=self.finish(h[:,-keep:],z.transpose(1,2).reshape(b,keep,d),False)
            valid=valid[:,-keep:]
        return h,x,valid


class Transduction(nn.Module):
    def __init__(self,d,heads):
        super().__init__()
        self.h=heads
        self.uvqk=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,4*d),nn.SiLU())
        self.norm=nn.LayerNorm(d)
        self.out=nn.Linear(d,d)
        self.pos=nn.Embedding(201,heads)
        self.time=nn.Embedding(24,heads)
        for m in (self.pos,self.time):
            nn.init.normal_(m.weight,std=.02)

    def forward(self,h,x,valid,age,final):
        b,n,d=h.shape
        def split(t):
            return self.uvqk(t).reshape(b,-1,4,self.h,d//self.h).permute(2,0,3,1,4).unbind(0)
        def update(t,u,z):
            return t+self.out(u.transpose(1,2).reshape_as(t)*self.norm(z.transpose(1,2).reshape_as(t)))
        def bias(delta,dt):
            p=self.pos(delta).movedim(-1,0)
            return p+self.time(torch.log2(1+dt.float()).long().clamp_max(23)).movedim(-1,1)
        u,v,q,k=split(h)
        a,r,s,t=split(x)
        idx=torch.arange(n,device=h.device)
        w=F.silu(s@k.transpose(-1,-2)+bias((n-idx)[None],age[:,None,:]))*valid[:,None,None,:]
        own=F.silu((s*t).sum(-1,keepdim=True)+(self.pos.weight[0]+self.time.weight[0])[None,:,None,None])
        x=update(x,a,(w@v+own*r)/(n+1))
        if not final:
            gap=idx[:,None]-idx
            dt=(age[:,None,:]-age[:,:,None]).clamp_min(0)
            w=F.silu(q@k.transpose(-1,-2)+bias(gap.clamp_min(0),dt))
            h=update(h,u,((w*((gap>=0)&valid[:,None,None,:]))@v)/(n+1))
        return h,x


class Rank(nn.Module):
    def __init__(self,kind,d,heads,layers,merge=1,absolute=True,relative=True):
        super().__init__()
        self.kind,self.merge=kind,merge
        self.absolute,self.relative=absolute,relative
        self.tag=nn.Embedding(128,3*d//4,padding_idx=0)
        self.bucket=nn.Embedding(10,d//4,padding_idx=0)
        self.person=nn.Embedding(1000,d)
        self.age=nn.Embedding(24,d,padding_idx=0)
        self.context=nn.Linear(12,d)
        self.readout=nn.Sequential(nn.Linear(3*d,2*d),nn.SiLU(),nn.Linear(2*d,1))
        if kind=='din':
            self.activation=nn.Sequential(nn.Linear(4*d,d//2),nn.SiLU(),nn.Linear(d//2,1))
            self.body=nn.Sequential(nn.Linear(4*d,3*d),nn.SiLU())
        elif kind=='hstu':
            self.query=nn.Linear(3*d,d)
            self.blocks=nn.ModuleList(Transduction(d,heads) for _ in range(layers))
            self.body=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,3*d))
        else:
            assert kind in ('one','long')
            self.position=nn.Embedding(200,d)
            if merge>1:
                assert kind=='long'
                self.patch=nn.Linear(d*merge,d)
            self.blocks=nn.ModuleList(Pyramid(d,heads,kind=='one') for _ in range(layers))
            self.body=nn.LayerNorm(3*d)

    def encode(self,t):
        return torch.cat([self.tag(t[...,0]),self.bucket(t[...,1])],-1)

    def forward(self,u,i,h,x,age):
        valid=h[...,0]!=0
        q=self.encode(i)
        elapsed=age if self.absolute else age*0
        hist=self.encode(h)+self.age(torch.where(valid,1+torch.log2(elapsed.float().clamp_min(1)).long(),0).clamp_max(23))
        user=self.person(u)[:,None].expand_as(q)
        ctx=self.context(x)
        if self.kind=='din':
            layer=self.activation[0]
            a,b,c,e=layer.weight.chunk(4,1)
            pair=F.linear(q[:,:,None]*hist[:,None],e)
            z=F.linear(q,a+c,layer.bias)[:,:,None]+F.linear(hist,b-c)[:,None]+pair
            w=self.activation[2](F.silu(z)).squeeze(-1)*valid[:,None]
            y=torch.cat([user,q,ctx,w@hist],-1)
        elif self.kind=='hstu':
            if not self.relative:
                age=age*0
            y=self.query(torch.cat([user,q,ctx],-1))
            hist,valid,age=hist.flip(1),valid.flip(1),age.flip(1)
            for j,block in enumerate(self.blocks):
                hist,y=block(hist,y,valid,age,j==len(self.blocks)-1)
        else:
            y=torch.stack([user,q,ctx],2)
            hist=(hist+self.position.weight[:hist.size(1)])*valid[...,None]
            if self.merge>1:
                hist=self.patch(hist.reshape(len(u),-1,hist.size(-1)*self.merge))
                valid=valid.reshape(len(u),-1,self.merge).any(-1)
            hist,valid=hist.flip(1),valid.flip(1)
            for j,block in enumerate(self.blocks):
                keep=0 if j==len(self.blocks)-1 else max(1,hist.size(1)//2)
                hist,y,valid=block(hist,y,valid,keep)
            y=y.flatten(2)
        return self.readout(self.body(y)).squeeze(-1)
