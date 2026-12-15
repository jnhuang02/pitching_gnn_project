"""GNN-Transformer pitch-type model.

  graph encoder : 2 x HeteroConv(TransformerConv) over the pitcher<->batter
                  matchup graph -> one embedding per pitcher and batter
  seq encoder   : Transformer encoder over the pitcher's previous pitches in
                  the game (class, outcome, velocity, location) with a CLS token
  head          : MLP over [pitcher emb, batter emb, CLS, context,
                  pitcher emb * context projection]

``use_graph=False`` swaps message passing for a per-node MLP on the same raw
node features: the ablation that measures what the graph adds.
"""
import torch
import torch.nn as nn
from torch_geometric.nn import HeteroConv, TransformerConv

from .config import NUM_CLASSES, SEQ_LEN
from .features import CONTEXT_DIM, OUTCOME_VOCAB, SEQ_NUM_DIM, SEQ_PAD, SEQ_VOCAB

P2B, B2P = ("pitcher", "faces", "batter"), ("batter", "faced_by", "pitcher")


class GraphEncoder(nn.Module):
    def __init__(self, p_dim, b_dim, edge_dim, hidden, layers=2, heads=4, use_graph=True):
        super().__init__()
        self.use_graph = use_graph
        self.inp = nn.ModuleDict({"pitcher": nn.Linear(p_dim, hidden), "batter": nn.Linear(b_dim, hidden)})
        self.convs = nn.ModuleList()
        self.mlps = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(layers):
            if use_graph:
                self.convs.append(HeteroConv({
                    et: TransformerConv(hidden, hidden // heads, heads=heads, edge_dim=edge_dim, dropout=0.1)
                    for et in (P2B, B2P)}, aggr="sum"))
            else:
                self.mlps.append(nn.ModuleDict({t: nn.Linear(hidden, hidden) for t in ("pitcher", "batter")}))
            self.norms.append(nn.ModuleDict({t: nn.LayerNorm(hidden) for t in ("pitcher", "batter")}))

    def forward(self, x_dict, edge_index, edge_attr):
        h = {t: torch.relu(self.inp[t](x)) for t, x in x_dict.items()}
        ei = {P2B: edge_index, B2P: edge_index.flip(0)}
        ea = {P2B: edge_attr, B2P: edge_attr}
        for i, norm in enumerate(self.norms):
            if self.use_graph:
                out = self.convs[i](h, ei, ea)
            else:
                out = {t: self.mlps[i][t](h[t]) for t in h}
            h = {t: norm[t](h[t] + torch.relu(out[t])) for t in h}  # residual
        return h["pitcher"], h["batter"]


class SequenceEncoder(nn.Module):
    def __init__(self, hidden, layers=2, heads=4):
        super().__init__()
        self.lab = nn.Embedding(SEQ_VOCAB, hidden, padding_idx=SEQ_PAD)
        self.out = nn.Embedding(OUTCOME_VOCAB, hidden)
        self.num = nn.Linear(SEQ_NUM_DIM, hidden)
        self.pos = nn.Parameter(torch.zeros(SEQ_LEN + 1, hidden))
        self.cls = nn.Parameter(torch.zeros(1, 1, hidden))
        layer = nn.TransformerEncoderLayer(hidden, heads, 2 * hidden, dropout=0.1, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        nn.init.normal_(self.pos, std=0.02)
        nn.init.normal_(self.cls, std=0.02)

    def forward(self, seq_label, seq_outcome, seq_num, seq_pad):
        tok = self.lab(seq_label) + self.out(seq_outcome) + self.num(seq_num)
        tok = torch.cat([self.cls.expand(tok.size(0), -1, -1), tok], 1) + self.pos
        pad = torch.cat([torch.zeros_like(seq_pad[:, :1]), seq_pad], 1)
        return self.enc(tok, src_key_padding_mask=pad)[:, 0]


class Head(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.ctx = nn.Sequential(nn.Linear(CONTEXT_DIM, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.mlp = nn.Sequential(
            nn.Linear(5 * hidden, 4 * hidden), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(4 * hidden, 2 * hidden), nn.ReLU(), nn.Linear(2 * hidden, NUM_CLASSES))

    def forward(self, hp, hb, hs, ctx):
        c = self.ctx(ctx)
        return self.mlp(torch.cat([hp, hb, hs, c, hp * c], 1))


class PitchGNNTransformer(nn.Module):
    def __init__(self, p_dim, b_dim, edge_dim, hidden=64, use_graph=True):
        super().__init__()
        self.graph = GraphEncoder(p_dim, b_dim, edge_dim, hidden, use_graph=use_graph)
        self.seq = SequenceEncoder(hidden)
        self.head = Head(hidden)

    def node_embeddings(self, g):
        return self.graph({"pitcher": g["x_pitcher"], "batter": g["x_batter"]}, g["edge_index"], g["edge_attr"])

    def forward(self, g, b, node_emb=None):
        hp_all, hb_all = node_emb if node_emb is not None else self.node_embeddings(g)
        hs = self.seq(b["seq_label"], b["seq_outcome"], b["seq_num"], b["seq_pad"])
        return self.head(hp_all[b["pitcher"]], hb_all[b["batter"]], hs, b["ctx"])


class ServingModel(nn.Module):
    """Graph embeddings frozen into lookup tables: what gets exported to ONNX.

    The matchup graph is static at inference time, so running message passing
    per request would be wasted work.
    """

    def __init__(self, model: PitchGNNTransformer, g):
        super().__init__()
        model.eval()
        with torch.no_grad():
            hp, hb = model.node_embeddings(g)
        self.register_buffer("hp", hp.detach().clone())
        self.register_buffer("hb", hb.detach().clone())
        self.seq, self.head = model.seq, model.head

    def forward(self, pitcher, batter, ctx, seq_label, seq_outcome, seq_num, seq_pad):
        hs = self.seq(seq_label, seq_outcome, seq_num, seq_pad)
        return torch.softmax(self.head(self.hp[pitcher], self.hb[batter], hs, ctx), -1)
