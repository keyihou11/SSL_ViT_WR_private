"""
Differentiable, supervised counterpart to the numpy/sklearn aggregators in
`aggregators.py`. Combines A-VLAD's structure (shared learnable cluster
centers + soft top-k assignment + residual) with X-VLAD's per-token
keep/discard gate, trained end-to-end via ArcFace + batch-hard triplet loss
on writer identity instead of a self-supervised proxy.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from components import MappingModule


class GatedVLADAggregator(nn.Module):
    """Aggregates one document's variable-length foreground patch-token set
    `[N, D]` into a fixed-size `[proj_dim]` embedding."""

    def __init__(self, dim=384, num_clusters=64, top_k=5, alpha_init=10.0,
                 use_gate=True, gate_discard_modes=1, gate_init_bias=2.0,
                 gate_keep_floor_ratio=0.5, proj_dim=384,
                 intra_norm=True, powernorm=True):
        super().__init__()
        if top_k <= 0 or top_k > num_clusters:
            raise ValueError('top_k must be in [1, num_clusters]')
        if not 0.0 <= gate_keep_floor_ratio <= 1.0:
            raise ValueError('gate_keep_floor_ratio must be in [0, 1]')
        if gate_discard_modes < 0:
            raise ValueError('gate_discard_modes must be non-negative')

        self.dim = dim
        self.num_clusters = num_clusters
        self.top_k = top_k
        self.use_gate = use_gate
        self.gate_keep_floor_ratio = gate_keep_floor_ratio
        self.intra_norm = intra_norm
        self.powernorm = powernorm

        self.log_alpha = nn.Parameter(torch.tensor(float(math.log(alpha_init))))
        self.centroids = nn.Parameter(torch.zeros(num_clusters, dim))

        gate_modes = 1 + gate_discard_modes
        self.gate = nn.Linear(dim, gate_modes)
        with torch.no_grad():
            self.gate.bias.zero_()
            self.gate.bias[0] = gate_init_bias
        for p in self.gate.parameters():
            p.requires_grad = use_gate

        self.proj = nn.Linear(num_clusters * dim, proj_dim)

    @torch.no_grad()
    def init_centroids(self, centers):
        """centers: [num_clusters, dim] float tensor (e.g. from MiniBatchKMeans)."""
        assert centers.shape == (self.num_clusters, self.dim)
        self.centroids.data.copy_(centers.to(self.centroids.dtype))

    def forward(self, tokens):
        """tokens: [N, D] foreground patch tokens of ONE document.
        Returns (embedding: [proj_dim], keep_prob: [N])."""
        if tokens.shape[0] == 0:
            raise ValueError('GatedVLADAggregator received an empty token set')

        alpha = self.log_alpha.exp()
        dist2 = torch.cdist(tokens.unsqueeze(0), self.centroids.unsqueeze(0)).squeeze(0).pow(2)  # [N, K]
        k = min(self.top_k, self.num_clusters)
        sel_dist2, sel_idx = torch.topk(dist2, k=k, dim=-1, largest=False)  # [N, k]
        weights = F.softmax(-alpha * sel_dist2, dim=-1)  # [N, k]

        if self.use_gate:
            gate_logits = self.gate(tokens)  # [N, 1+g]
            learned_keep = F.softmax(gate_logits, dim=-1)[:, 0]  # [N]
            keep_prob = ((1.0 - self.gate_keep_floor_ratio) * torch.ones_like(learned_keep)
                         + self.gate_keep_floor_ratio * learned_keep)
            weights = weights * keep_prob.unsqueeze(-1)
        else:
            keep_prob = tokens.new_ones(tokens.shape[0])

        residuals = tokens.new_zeros(self.num_clusters, self.dim)
        for j in range(k):
            idx_j = sel_idx[:, j]
            w_j = weights[:, j]
            residuals.index_add_(0, idx_j, (tokens - self.centroids[idx_j]) * w_j.unsqueeze(-1))

        if self.intra_norm:
            residuals = F.normalize(residuals, p=2, dim=1, eps=1e-12)
        vlad = residuals.flatten()
        if self.powernorm:
            vlad = torch.sign(vlad) * torch.sqrt(torch.abs(vlad) + 1e-12)
        vlad = F.normalize(vlad, p=2, dim=0, eps=1e-12)
        emb = F.normalize(self.proj(vlad), p=2, dim=0, eps=1e-12)
        return emb, keep_prob


class ArcFaceHead(nn.Module):
    """Standard additive-angular-margin softmax (cos(theta+m) formulation,
    numerically stable under fp16 autocast — always run in fp32)."""

    def __init__(self, embed_dim, num_classes, s=30.0, m=0.30):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, embed_dim))
        nn.init.xavier_uniform_(self.weight)
        self.s = s
        self.m = m
        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.threshold = math.cos(math.pi - m)

    def forward(self, embeddings, labels):
        """embeddings: [B, D] (any scale/normalization; renormalized here). labels: [B] long."""
        with torch.cuda.amp.autocast(enabled=False):
            emb = F.normalize(embeddings.float(), p=2, dim=1)
            W = F.normalize(self.weight.float(), p=2, dim=1)
            cosine = emb @ W.t()  # [B, C]
            sine = torch.sqrt((1.0 - cosine.pow(2)).clamp(min=0.0))
            phi = cosine * self.cos_m - sine * self.sin_m  # cos(theta + m)
            phi = torch.where(cosine > self.threshold, phi, cosine - self.m * sine)
            one_hot = F.one_hot(labels, num_classes=self.weight.shape[0]).float()
            logits = (cosine * (1.0 - one_hot) + phi * one_hot) * self.s
            return F.cross_entropy(logits, labels)


def batch_hard_triplet_loss(embeddings, labels, margin=0.3):
    """embeddings: [B, D] (L2-normalized). labels: [B] long. Per-anchor hardest
    same-label positive / hardest different-label negative, hinge loss."""
    dist = torch.cdist(embeddings, embeddings, p=2)  # [B, B]
    same = labels.unsqueeze(0).eq(labels.unsqueeze(1))
    same = same & ~torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    diff = ~same & ~torch.eye(len(labels), dtype=torch.bool, device=labels.device)

    dist_ap = dist.masked_fill(~same, float('-inf')).max(dim=1).values
    dist_an = dist.masked_fill(~diff, float('inf')).min(dim=1).values
    valid = torch.isfinite(dist_ap) & torch.isfinite(dist_an)
    if not valid.any():
        return embeddings.new_tensor(0.0)
    return F.relu(dist_ap[valid] - dist_an[valid] + margin).mean()


def load_trained_aggregator(checkpoint_path, device='cuda'):
    """Reconstruct a GatedVLADAggregator from a train_supervised_aggregator.py
    checkpoint. Shape-defining hyperparameters (num_clusters, dim, gate modes,
    proj_dim) are inferred directly from the saved state_dict tensors -- more
    robust than re-deriving them from the stored args, which could drift.
    Behavioral-only hyperparameters (top_k, use_gate, gate_keep_floor_ratio)
    come from the stored args (they don't affect parameter shapes)."""
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    train_args = ckpt['args']
    agg_state = ckpt['aggregator']
    num_clusters, dim = agg_state['centroids'].shape
    gate_modes = agg_state['gate.bias'].shape[0]
    proj_dim = agg_state['proj.bias'].shape[0]
    aggregator = GatedVLADAggregator(
        dim=dim,
        num_clusters=num_clusters,
        top_k=train_args.agg_top_k,
        use_gate=train_args.agg_use_gate,
        gate_discard_modes=gate_modes - 1,
        gate_keep_floor_ratio=train_args.agg_gate_keep_floor_ratio,
        proj_dim=proj_dim,
    )
    aggregator.load_state_dict(agg_state)
    aggregator.to(device).eval()
    return aggregator, train_args


class SupervisedGatedVLAD(MappingModule):
    """Inference-time wrapper: applies an already-trained GatedVLADAggregator
    (frozen, no fitting step) to cached on-disk foreground-token descriptors,
    for use in pipeline.py's extract-then-aggregate-then-retrieve flow. Unlike
    VLAD/SuperVLAD this is NOT a TrainingModule -- there is nothing to fit,
    the aggregator was already trained end-to-end with the backbone."""

    def __init__(self, checkpoint_path, device='cuda'):
        self.aggregator, _ = load_trained_aggregator(checkpoint_path, device=device)
        self.device = device
        self.n_workers = 1  # GPU-bound; avoid thread contention over one CUDA context
        self.from_dir = None

    def process(self, document):
        desc = document.load_features_from_disk(self.from_dir)
        desc = desc.to(self.device).float()
        if desc.shape[0] == 0:
            desc = torch.zeros((1, self.aggregator.dim), device=self.device)
        with torch.no_grad():
            emb, _ = self.aggregator(desc)
        emb = emb.detach().cpu().numpy().reshape(1, -1)
        if document.encoding is None:
            document.encoding = emb
        else:
            document.encoding = np.concatenate([document.encoding, emb], axis=1)
