"""HyFormer for candidate-list ranking, equations 3–15 of arXiv:2601.12681.
Three independent full Transformer history encodings with shared weights,
six field-conditioned queries and four non-sequential tokens.
"""
import torch
from torch import nn
from torch.nn import functional as F

D=40
HEADS=4
LENGTHS=(200,100,20)


def mix(x):
    # T tokens each contribute D/T channels to each new token. No cross-item mixing.
    tokens=x.shape[-2]
    return x.unflatten(-1,(tokens,-1)).transpose(-3,-2).flatten(-2)


class TokenLinear(nn.Module):
    def __init__(self,n,a,b):
        super().__init__()
        self.w=nn.Parameter(torch.empty(n,a,b).uniform_(-a**-.5,a**-.5))
        self.b=nn.Parameter(torch.zeros(n,b))

    def forward(self,x):
        return torch.einsum('...ti,tio->...to',x,self.w)+self.b


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.TransformerEncoderLayer(D,HEADS,D*2,dropout=0.,
            activation='gelu',batch_first=True,norm_first=True)
        self.kv=nn.Linear(D,2*D)
        self.q=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,D))
        self.o=nn.Linear(D,D)
        self.norm=nn.LayerNorm(D)
        self.boost=nn.Sequential(TokenLinear(10,D,D),nn.SiLU(),TokenLinear(10,D,D))

    def decode(self,h,q,valid,bias=None):
        b,c,n,d=q.shape
        # Avoid softmax over an empty stream, then explicitly zero its output.
        safe=valid | ~valid.any(1,keepdim=True)
        h=self.encoder(h,src_key_padding_mask=~safe)
        k,v=self.kv(h).chunk(2,-1)
        def split(x):
            return x.reshape(b,-1,HEADS,d//HEADS).transpose(1,2)
        mask=safe[:,None,None,:]
        if bias is not None:
            mask=bias.masked_fill(~mask,-torch.inf)
        z=F.scaled_dot_product_attention(split(self.q(q)),split(k),split(v),attn_mask=mask)
        z=self.o(z.transpose(1,2).reshape_as(q))
        return h,(q+z)*valid.any(1)[:,None,None,None]

    def forward(self,streams,qs,fields,mode,gate=None):
        updated=[]
        for j,(hist,mask,*extra) in enumerate(streams):
            q=qs[:,:,2*j:2*j+2]
            if mode!='no_decode':
                hist,q=self.decode(hist,q,mask,*extra)
                streams[j]=(hist,mask,*extra)
            if gate is not None and j:
                q=q*gate[:,:,j-1,None,None]
            updated.append(q)
        tokens=torch.cat([*updated,fields],2)
        if mode!='no_boost':
            v=self.norm(tokens)
            tokens=tokens+self.boost(v if mode=='no_mix' else mix(v))
        return tokens[:,:,:6],tokens[:,:,6:]


class HyFormer(nn.Module):
    def __init__(self,mode='best'):
        super().__init__()
        self.mode=mode
        self.tag=nn.Embedding(128,30,padding_idx=0)
        self.duration=nn.Embedding(10,10,padding_idx=0)
        self.person=nn.Embedding(1000,D)
        self.time=nn.Embedding(24,D,padding_idx=0)
        self.pos=nn.Embedding(200,D)
        self.behavior=nn.Embedding(3,D)
        self.heat=nn.Linear(7,D)
        self.match=nn.Linear(5,D)
        self.generator=nn.Sequential(TokenLinear(6,D*5,D),nn.SiLU(),TokenLinear(6,D,D))
        self.layers=nn.ModuleList([Layer(),Layer()])
        self.head=nn.Sequential(nn.LayerNorm(10*D),nn.Linear(10*D,80),nn.SiLU(),nn.Linear(80,1))
        if mode=='global_pool':
            self.global_pool=nn.Linear(3*D,D,bias=False)
        if mode=='deep':
            self.layers.append(Layer())

    def encode(self,item):
        return torch.cat([self.tag(item[...,0]),self.duration(item[...,1])],-1)

    def forward(self,u,i,h,x,t):
        b,c=i.shape[:2]
        fields=torch.stack([self.person(u)[:,None].expand(-1,c,-1),self.encode(i),
                            self.heat(x[...,:7]),self.match(x[...,7:])],2)
        streams=[]
        means=[]
        lengths=getattr(self,'lengths',LENGTHS)
        for j,(items,age) in enumerate(zip(h.split(lengths,1),t.split(lengths,1))):
            valid=items[...,0]!=0
            if (j and self.mode=='single') or (j==1 and self.mode=='no_click') or (j==2 and self.mode=='no_like'):
                valid=torch.zeros_like(valid)
            bins=(1+torch.log2(age.float().clamp_min(1)).long()).clamp_max(23)
            z=self.history_token(items,bins,j)
            z=z*valid[...,None]
            if j==0 and hasattr(self,'time_bias'):
                streams.append((z,valid,self.time_bias(age,valid)))
            else:
                streams.append((z,valid))
            means.append(z.sum(1)/valid.sum(1,keepdim=True).clamp_min(1))
        pooled=torch.stack(means,1).repeat_interleave(2,dim=1)[:,None].expand(-1,c,-1,-1)
        if self.mode=='no_pool':
            pooled=torch.zeros_like(pooled)
        if self.mode=='global_pool':
            pooled=pooled+self.global_pool(torch.cat(means,-1))[:,None,None]
        raw=fields.flatten(2)[:,:,None].expand(-1,-1,6,-1)
        q0=self.generator(torch.cat([raw,pooled],-1))
        gate=self.behavior_gate(fields,means) if hasattr(self,'behavior_gate') else None
        q=q0
        for layer in self.layers:
            if self.mode=='reset':
                q=q0
            if self.mode=='one_query':
                q=q[:,:,::2].repeat_interleave(2,dim=2)
            q,fields=layer(streams,q,fields,self.mode,gate)
        return self.head(torch.cat([q,fields],2).flatten(2)).squeeze(-1)

    def history_token(self,items,bins,j):
        return self.encode(items)+self.time(bins)+self.pos.weight[:items.size(1)]+self.behavior.weight[j]
