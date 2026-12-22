"""Compact OneTrans adaptation. https://arxiv.org/abs/2510.26104
One causal sequence per candidate: 50 events, user, video, dense context.
Compute shared history K/V once per user. No candidate-to-candidate attention.
"""
import math
import torch
from torch import nn


class Mixed(nn.Module):
    """One sequence projection and three independent non-sequential projections."""
    def __init__(self,fn):
        super().__init__()
        self.events = fn()
        self.fields = nn.ModuleList(fn() for _ in range(3))

    def fields_only(self,x):
        return torch.stack([layer(x[:,:,i]) for i,layer in enumerate(self.fields)],2)


class Block(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.pre = nn.LayerNorm(width)
        self.qkv = Mixed(lambda:nn.Linear(width,3*width))
        self.proj = Mixed(lambda:nn.Linear(width,width))
        self.post = nn.LayerNorm(width)
        self.ff = Mixed(lambda:nn.Sequential(nn.Linear(width,2*width),nn.SiLU(),
                                              nn.Linear(2*width,width)))
        self.scale = 1/math.sqrt(width)

    def forward(self,h,x,valid,keep):
        # Single head. History tokens cannot attend to the following fields.
        q,k,v = self.qkv.events(self.pre(h)).chunk(3,-1)
        a,b,c = self.qkv.fields_only(self.pre(x)).chunk(3,-1)
        n = h.shape[1]
        ns = x.shape[2]
        hs = torch.bmm(a.flatten(1,2),k.transpose(1,2)).unflatten(1,(x.shape[1],ns))
        hs = hs.masked_fill(~valid[:,None,None,:],-1e8)
        local = (a@b.transpose(-2,-1)).masked_fill(
            torch.ones(ns,ns,dtype=torch.bool,device=h.device).triu(1),-1e8)
        w = (torch.cat([hs,local],-1)*self.scale).softmax(-1)
        z = torch.bmm(w[...,:n].flatten(1,2),v).reshape_as(a)+w[...,n:]@c
        x = x+self.proj.fields_only(z)
        x = x+self.ff.fields_only(self.post(x))
        if not keep:
            return h,x,valid
        causal = torch.ones(n,n,dtype=torch.bool,device=h.device).tril()[-keep:]
        att = (q[:,-keep:]@k.transpose(1,2))*self.scale
        att = att.masked_fill(~(causal & valid[:,None,:]),-1e8).softmax(-1)
        h = h[:,-keep:]+self.proj.events(att@v)
        h = h+self.ff.events(self.post(h))
        return h,x,valid[:,-keep:]


class Unified(nn.Module):
    def __init__(self,features):
        super().__init__()
        width = 12
        self.position = nn.Embedding(50,width)
        self.history = nn.Linear(8,width)
        self.user = nn.Linear(8,width)
        self.video = nn.Linear(8,width)
        self.context = nn.Linear(features,width)
        self.first = Block(width)
        self.second = Block(width)
        self.output = nn.Sequential(nn.LayerNorm(3*width),nn.Linear(3*width,48),nn.SiLU())

    def forward(self,user,item,history,valid,dense):
        x = torch.stack([self.user(user)[:,None].expand(-1,item.shape[1],-1),
                         self.video(item),self.context(dense)],2)
        # Input history is reverse chronological. Preserve age indices before flipping.
        h = (self.history(history)+self.position.weight).flip(1)
        h,x,mask = self.first(h,x,valid.flip(1),16)
        _,x,_ = self.second(h,x,mask,0)
        return self.output(x.flatten(2))
