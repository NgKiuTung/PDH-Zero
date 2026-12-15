"""Frozen response-v2 public tile projection."""
import torch
from torch import nn
from torch.nn import functional as F

def features(obs):
    """按原有顺序构造冻结逐牌投影。"""
    n=len(obs)
    public=obs[:,68:476].reshape(n,4,3,34)
    opp=public[:,1:]
    own=obs[:,:34,None].transpose(1,2).expand(-1,3,-1)
    visible=public[:,:,:2].sum(1)[:,None].expand(-1,3,-1,-1)
    tile=torch.arange(34,device=obs.device)
    suit=F.one_hot(tile//9,4).float()
    def across(x):
        """按相对座位广播。"""
        return x.expand(n,3,34)
    columns=[own,*opp.unbind(2),*visible.unbind(2),across(tile.ge(27).float()),
             across(((tile%9==0)|(tile%9==8)).logical_and(tile<27).float()),
             across(obs[:,555,None,None]),across(opp[:,:,1].sum(-1,keepdim=True)/4),
             across(opp[:,:,0].sum(-1,keepdim=True)/8)]
    for x in (opp[:,:,0],opp[:,:,1],own):
        columns.append((x@suit)@suit.T/4)
        for k in (-2,-1,1,2):
            idx=(tile+k).clamp(0,33)
            valid=(tile<27)&(tile//9==(tile+k)//9)
            columns.append(x.index_select(-1,idx)*valid)
    return torch.stack(columns,-1)

def make():
    """恢复已验证的逐牌头结构。"""
    return nn.Sequential(nn.Linear(26,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,2))

