"""PitchNet (MLB, 2020) and a graph extension of it.

PitchNet: one shared network over tracking features + a learned pitcher
embedding, single hidden layer. During training pitcher ids are randomly
replaced by a GENERIC id (index 0) so there is a fallback for debuting pitchers.

PitchNetGNN: the pitcher embedding is produced by GraphSAGE over a pitcher
similarity graph (kNN on label-free arsenal fingerprints). Input per node =
fingerprint projection + id embedding (generic for unknown / masked pitchers),
so a debuting pitcher's embedding is built from the known pitchers whose
arsenals look like his: an automated version of the article's manual
"average the embeddings of similar pitchers" initialization.
"""
import torch
import torch.nn as nn
from torch_geometric.nn import SAGEConv

from ..config import NUM_CLASSES


class PitchHead(nn.Module):
    def __init__(self, x_dim, emb_dim, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(x_dim + emb_dim, hidden), nn.ReLU(), nn.Linear(hidden, NUM_CLASSES))

    def forward(self, x, emb):
        return self.net(torch.cat([x, emb], 1))


class PitchNet(nn.Module):
    def __init__(self, n_ids, x_dim, emb_dim=32, mask_p=0.1):
        super().__init__()
        self.emb = nn.Embedding(n_ids, emb_dim)  # row 0 = generic pitcher
        self.head = PitchHead(x_dim, emb_dim)
        self.mask_p = mask_p

    def forward(self, x, pid, emb_override=None):
        if self.training and self.mask_p > 0:
            pid = torch.where(torch.rand_like(pid, dtype=torch.float) < self.mask_p, torch.zeros_like(pid), pid)
        e = self.emb(pid) if emb_override is None else emb_override
        return self.head(x, e)


class PitchNetGNN(nn.Module):
    def __init__(self, n_ids, fp_dim, x_dim, emb_dim=32, node_mask_p=0.15):
        super().__init__()
        self.id_emb = nn.Embedding(n_ids, emb_dim)
        self.fp = nn.Sequential(nn.Linear(fp_dim, 64), nn.ReLU(), nn.Linear(64, emb_dim))
        self.convs = nn.ModuleList([SAGEConv(emb_dim, emb_dim), SAGEConv(emb_dim, emb_dim)])
        self.norms = nn.ModuleList([nn.LayerNorm(emb_dim), nn.LayerNorm(emb_dim)])
        self.head = PitchHead(x_dim, emb_dim)
        self.node_mask_p = node_mask_p

    def node_embeddings(self, fp, node_id, edge_index, fp_debut=None):
        """fp [V, F]; node_id [V] (0 = generic/unknown); returns [V, emb].

        Training simulates debuts: a random subset of nodes loses its id AND,
        if ``fp_debut`` is given, swaps to a fingerprint built from only its
        first few pitches (as noisy as a real debut's).
        """
        if self.training and self.node_mask_p > 0:
            masked = torch.rand(node_id.shape, device=node_id.device) < self.node_mask_p
            node_id = torch.where(masked, torch.zeros_like(node_id), node_id)
            if fp_debut is not None:
                fp = torch.where(masked[:, None], fp_debut, fp)
        h = self.fp(fp) + self.id_emb(node_id)
        for conv, norm in zip(self.convs, self.norms):
            h = norm(h + torch.relu(conv(h, edge_index)))
        return h

    def forward(self, x, node, graph, node_emb=None):
        h = (self.node_embeddings(graph["fp"], graph["node_id"], graph["edge_index"], graph.get("fp_debut"))
             if node_emb is None else node_emb)
        return self.head(x, h[node])
