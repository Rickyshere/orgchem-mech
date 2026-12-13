"""Experimental transition policy. Every action is a complete, concerted edit set."""
from __future__ import annotations

import torch
from torch import nn

from .polar_edit_model import PolarEditNet


class PolarStepNet(PolarEditNet):
    """Predict source atoms, destination conditioned on source, local edits and termination."""
    def __init__(self):
        super().__init__()
        self.source = nn.Linear(64, 1)
        self.query = nn.Linear(64, 16)
        self.key = nn.Linear(64, 16)
        self.geometry = nn.Linear(12, 1)
        self.flow = nn.Linear(4, 3, bias=False)
        self.stop = nn.Sequential(nn.Linear(64,32), nn.SiLU(), nn.Linear(32,1))

    def forward(self, x, pair, u, v, src, dst, batch, n):
        h, pooled = self.encode(x,src,dst,batch,n)
        bonds, charges, lengths = self.edit_heads(h,pooled,pair,u,v)
        donor = self.source(h).squeeze(1)
        q, k = self.query(h), self.key(h)
        geometry = self.geometry(pair).squeeze(1)
        uv = (q[u]*k[v]).sum(1)*0.25 + geometry
        vu = (q[v]*k[u]).sum(1)*0.25 + geometry
        # Symmetrize only after conditioning each direction on its donor.
        signal = torch.stack((donor[u]+donor[v], (donor[u]-donor[v]).abs(), uv+vu,
                              torch.maximum(donor[u]+uv, donor[v]+vu)), dim=1)
        return bonds+self.flow(signal), charges, lengths, self.stop(pooled).squeeze(1), donor, torch.cat((uv,vu))


class ConditionalStop(nn.Module):
    """Stop after a transition, conditioned on the input and current graph embeddings."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, initial, current):
        return self.net(torch.cat((current, current - initial), dim=1)).squeeze(1)


def grouped_log_softmax(values, groups, n):
    maxima = values.new_full((n,),-torch.inf).scatter_reduce_(0,groups,values.detach(),reduce='amax')
    centered = values - maxima[groups]
    sums = values.new_zeros(n).index_add_(0,groups,centered.exp())
    return centered-sums[groups].log()
