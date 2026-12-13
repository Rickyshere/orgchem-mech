"""Template-free graph policy for signed bond-order edits and formal-charge changes."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .polar_edit_graph import EditGraph, MAX_EDITS, NODE_DIM, PAIR_DIM, SCHEMA, canonical, make_graph


def pack_graphs(graphs: list[EditGraph], device: str | torch.device):
    offsets = np.cumsum([0] + [len(g.nodes) for g in graphs])
    u, v = np.concatenate([g.pairs + off for g, off in zip(graphs, offsets[:-1], strict=True)], axis=1)
    links = np.concatenate([g.orders > 0 for g in graphs])
    src, dst = u[links], v[links]
    tensors = (np.concatenate([g.x for g in graphs]), np.concatenate([g.edges for g in graphs]),
               u, v, np.r_[src, dst], np.r_[dst, src],
               np.repeat(np.arange(len(graphs)), np.diff(offsets)))
    return tuple(torch.as_tensor(a, device=device) for a in tensors) + (len(graphs),)


class PolarEditNet(nn.Module):
    """Permutation-equivariant atom encoder, symmetric edge head and two auxiliary heads."""
    def __init__(self, layers: int = 3, hidden: int = 64):
        super().__init__()
        self.config = {'layers': layers, 'hidden': hidden}
        self.input = nn.Sequential(nn.Linear(NODE_DIM, hidden), nn.SiLU())
        self.updates = nn.ModuleList(nn.Sequential(nn.Linear(2 * hidden, hidden), nn.SiLU(),
                                                   nn.Linear(hidden, hidden)) for _ in range(layers))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.pair = nn.Sequential(nn.Linear(3 * hidden + PAIR_DIM, hidden), nn.SiLU(),
                                  nn.Linear(hidden, hidden // 2), nn.SiLU(), nn.Linear(hidden // 2, 3))
        self.charge = nn.Linear(hidden, 3)
        self.count = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, MAX_EDITS))

    def encode(self, x, src, dst, batch, n):
        h = self.input(x)
        for update, norm in zip(self.updates, self.norms, strict=True):
            neigh = torch.zeros_like(h).index_add_(0, dst, h[src])
            h = norm(h + update(torch.cat([h, neigh], dim=1)))
        graph = h.new_zeros((n, h.size(1))).index_add_(0, batch, h)
        graph = graph / h.new_zeros(n).index_add_(0, batch, h.new_ones(len(batch))).sqrt()[:, None]
        return h, graph

    def edit_heads(self, h, graph, pair, u, v):
        a, b = h[u], h[v]
        logits = self.pair(torch.cat([a + b, (a - b).abs(), a * b, pair], dim=1))
        return logits, self.charge(h), self.count(graph)

    def forward(self, x, pair, u, v, src, dst, batch, n):
        h, graph = self.encode(x, src, dst, batch, n)
        return self.edit_heads(h, graph, pair, u, v)


@dataclass(frozen=True)
class EditScores:
    bonds: np.ndarray  # log odds of (-1,+1) versus no edit
    charges: np.ndarray
    lengths: np.ndarray  # log probabilities of 1 .. MAX_EDITS


@torch.inference_mode()
def score_graphs(model: PolarEditNet, graphs: list[EditGraph]) -> list[EditScores]:
    pred, charge, size = model(*pack_graphs(graphs, next(model.parameters()).device))
    def odds(t):
        return (t[:, 1:] - t[:, :1]).cpu().numpy()
    edges = np.split(odds(pred), np.cumsum([len(g.edges) for g in graphs[:-1]]))
    nodes = np.split(odds(charge), np.cumsum([len(g.nodes) for g in graphs[:-1]]))
    return [EditScores(*row) for row in zip(edges, nodes, size.log_softmax(1).cpu().numpy(), strict=True)]


def load_policy(path: str | Path) -> PolarEditNet:
    source = Path(path).resolve(strict=True)
    return _load_policy(source, source.stat().st_mtime_ns)


@lru_cache(maxsize=2)
def _load_policy(path: Path, modified_ns: int) -> PolarEditNet:
    data = torch.load(path, weights_only=True, map_location='cpu')
    configs = [{'layers': 3, 'hidden': width} for width in (64, 192, 384)]
    if data.get('schema') != SCHEMA or data.get('config') not in configs:
        raise ValueError('Unexpected polar edit checkpoint schema or dimensions')
    # Model construction should not reset or advance the calling application's RNG.
    with torch.random.fork_rng(devices=[]):
        model = PolarEditNet(**data['config'])
    model.load_state_dict(data['weights'])
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError('Non-finite polar edit weights')
    return model.eval()
