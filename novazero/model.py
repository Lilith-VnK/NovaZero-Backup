"""PyTorch model: sparse half-king feature transformer + dense MLP with WDL and policy heads."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoding import NUM_POLICY
from .features import NUM_FEATURES_PADDED
from .phase_signal import MAX_EXPERTS


class NovaNet(nn.Module):
    def __init__(self, hidden: int = 64, hidden2: int = 64, sparse_grad: bool = False,
                 policy_size: int = NUM_POLICY, init_scale: float = 0.01, bias_init: float = 0.0,
                 num_features: int = NUM_FEATURES_PADDED,
                 wdl_experts: int = 1, gate_hidden: int = 0):
        super().__init__()
        self.num_features = int(num_features)
        self.emb = nn.EmbeddingBag(self.num_features, hidden, mode="sum", sparse=sparse_grad)
        nn.init.normal_(self.emb.weight, std=init_scale)
        self.b0 = nn.Parameter(torch.full((hidden,), float(bias_init)))
        self.fc1 = nn.Linear(hidden, hidden2)
        self.b1 = nn.Parameter(torch.full((hidden2,), float(bias_init)))
        self.wdl_experts = int(wdl_experts)
        if not 1 <= self.wdl_experts <= MAX_EXPERTS:
            raise ValueError(f"wdl_experts must be in [1, {MAX_EXPERTS}], got {wdl_experts}")
        if int(gate_hidden) > 0 and self.wdl_experts < 2:
            raise ValueError("gate_hidden requires at least 2 WDL experts")
        if self.wdl_experts > 1:
            self.wdl = nn.ModuleList([nn.Linear(hidden2, 3) for _ in range(self.wdl_experts)])
        else:
            self.wdl = nn.Linear(hidden2, 3)
        self.pol = nn.Linear(hidden2, policy_size)
        self.gate_hidden = int(gate_hidden)
        if self.gate_hidden > 0:
            self.gate = nn.Sequential(nn.Linear(1, self.gate_hidden), nn.ReLU(),
                                      nn.Linear(self.gate_hidden, 1))
        self.hidden = hidden
        self.hidden2 = hidden2

    def forward(self, inputs: torch.Tensor, offsets: torch.Tensor,
                expert_id: torch.Tensor | None = None,
                gate_value: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.emb(inputs, offsets) + self.b0
        z = torch.clamp(z, 0.0, 1.0)
        h = self.fc1(z)
        h = torch.clamp(h, 0.0, 1.0)
        return self.wdl_head(h, expert_id, gate_value), self.pol(h)

    def wdl_head(self, h: torch.Tensor, expert_id: torch.Tensor | None = None,
                 gate_value: torch.Tensor | None = None) -> torch.Tensor:
        if self.wdl_experts == 1:
            return self.wdl(h)
        if self.gate_hidden > 0:
            # Soft gated mixture over the first two experts; expert_id hard-selects beyond that.
            if gate_value is None:
                g = torch.sigmoid(self.gate(expert_id.to(h.dtype).unsqueeze(-1) * 0.0))
            else:
                g = torch.sigmoid(self.gate(gate_value.unsqueeze(-1)))
            if self.wdl_experts == 2:
                return g * self.wdl[0](h) + (1.0 - g) * self.wdl[1](h)
            mixed = g * self.wdl[0](h) + (1.0 - g) * self.wdl[1](h)
            hard = torch.stack([w(h) for w in self.wdl], dim=1)
            sel = expert_id.clamp(0, self.wdl_experts - 1)
            out = hard.gather(1, sel.view(-1, 1, 1).expand(-1, 1, 3)).squeeze(1)
            soft_mask = sel < 2
            out[soft_mask] = mixed[soft_mask]
            return out
        # Hard selection.
        stacked = torch.stack([w(h) for w in self.wdl], dim=1)  # [B, E, 3]
        sel = expert_id.clamp(0, self.wdl_experts - 1)
        gather_idx = sel.view(-1, 1, 1).expand(-1, 1, 3)
        return stacked.gather(1, gather_idx).squeeze(1)

    def forward_features(self, features: torch.Tensor,
                         expert_id: torch.Tensor | None = None,
                         gate_value: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """features: [B, K] index tensor with PAD_FEATURE for padding."""
        mask = features < self.num_features - 1
        inputs = features[mask]
        lengths = mask.sum(dim=1)
        offsets = torch.cumsum(lengths, dim=0) - lengths
        return self.forward(inputs, offsets, expert_id, gate_value)


def wdl_loss(logits: torch.Tensor, target: torch.Tensor,
             sample_weight: torch.Tensor | None = None) -> torch.Tensor:
    logp = F.log_softmax(logits, dim=-1)
    per = -(target * logp).sum(dim=-1)
    if sample_weight is None:
        return per.mean()
    return (per * sample_weight).sum() / sample_weight.sum().clamp_min(1e-8)


def masked_policy_logits(logits: torch.Tensor, pol_idx: torch.Tensor,
                         pol_len: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mask policy logits to the legal moves without leaking padding index 0 into the softmax."""
    B, M = pol_idx.shape
    device = logits.device
    cols = torch.arange(M, device=device).unsqueeze(0)
    valid = cols < pol_len.unsqueeze(1)
    safe_idx = torch.where(valid, pol_idx.long(), torch.zeros_like(pol_idx.long()))
    legal = torch.zeros_like(logits, dtype=torch.bool)
    rows = torch.arange(B, device=device).unsqueeze(1).expand(B, M)
    legal[rows[valid], safe_idx[valid]] = True
    masked = logits.masked_fill(~legal, -1e9)
    return masked, safe_idx, valid


def policy_loss(logits: torch.Tensor, pol_idx: torch.Tensor, pol_prob: torch.Tensor,
                pol_len: torch.Tensor) -> torch.Tensor:
    masked, safe_idx, valid = masked_policy_logits(logits, pol_idx, pol_len)
    logp = F.log_softmax(masked, dim=-1).gather(1, safe_idx)
    return -((pol_prob * logp * valid).sum(dim=-1)).mean()
