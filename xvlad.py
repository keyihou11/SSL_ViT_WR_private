"""
X-VLAD aggregator, copied from Tim Raven's writer-retrieval-at-scale
(models/decoders/xvlad_decoder.py, class XVLAD) with the gated/residual
extensions removed -- those default to off there, so the forward pass below is
the paper's X-VLAD unchanged.

Each head projects the tokens, assigns them softly to C kept + G ghost clusters
with a learned Linear (no centroids, no residuals), sum-pools per cluster, and
drops the ghost clusters. Head outputs are concatenated per cluster,
intra-normalized, flattened and L2-normalized: output dim = C * dim.

per_head_norm: the paper (Sec. 4.2) says each head's output is L2-normalized
before concatenation, but Tim's code concatenates first and then normalizes per
cluster -- with one kept cluster per head that is a single L2 over all heads, so
heads with larger norms dominate. Off (default) = the code, on = the paper text.
"""
import torch
from torch import nn
from torch.nn import functional as F


class XVLAD(nn.Module):
    def __init__(self, num_clusters, ghost_clusters, dim, nhead=1, no_intra_norm=False, per_head_norm=False):
        super().__init__()
        self.per_head_norm = per_head_norm
        if dim % nhead != 0:
            raise ValueError(f"dim ({dim}) must be divisible by nhead ({nhead})")
        self.num_clusters = num_clusters
        self.ghost_clusters = ghost_clusters
        self.dim = dim
        self.nhead = nhead
        self.head_dim = dim // nhead
        self.no_intra_norm = no_intra_norm
        total_clusters = num_clusters + ghost_clusters
        self.head_projections = nn.ModuleList(
            [nn.Linear(dim, self.head_dim) for _ in range(nhead)])
        self.assignment_heads = nn.ModuleList(
            [nn.Linear(self.head_dim, total_clusters) for _ in range(nhead)])

    def forward(self, x):
        """x: (B, N, dim) -> (B, num_clusters * dim), L2-normalized."""
        pooled_heads = []
        for head_index in range(self.nhead):
            projected = self.head_projections[head_index](x)  # (B, N, d_head)
            assignments = F.softmax(self.assignment_heads[head_index](projected), dim=-1)  # (B, N, C+G)
            pooled = (assignments.unsqueeze(-1) * projected.unsqueeze(2)).sum(dim=1)  # (B, C+G, d_head)
            pooled = pooled[:, :self.num_clusters, :]  # drop ghost clusters
            if self.per_head_norm:
                pooled = F.normalize(pooled, p=2, dim=2)
            pooled_heads.append(pooled)
        pooled_all = torch.cat(pooled_heads, dim=2)  # (B, C, dim)
        if not self.no_intra_norm:
            pooled_all = F.normalize(pooled_all, p=2, dim=2)
        pooled_all = pooled_all.reshape(pooled_all.size(0), -1)
        return F.normalize(pooled_all, p=2, dim=1)


class XVLADHead(nn.Module):
    """What sits between the backbone and the embedding in Tim's Patchformer when
    num_encoder_layers=0: dropout on the backbone features, a Linear to d_model
    (patch_proj), then X-VLAD."""

    def __init__(self, in_dim, d_model=256, nhead=4, num_clusters=1, ghost_clusters=2, dropout=0.3,
                 per_head_norm=False):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.proj = nn.Identity() if in_dim == d_model else nn.Linear(in_dim, d_model)
        self.xvlad = XVLAD(num_clusters, ghost_clusters, d_model, nhead=nhead, per_head_norm=per_head_norm)
        self.out_dim = num_clusters * d_model

    def forward(self, tokens):
        """tokens: (B, N, in_dim) -> (B, out_dim)."""
        return self.xvlad(self.proj(self.dropout(tokens)))
