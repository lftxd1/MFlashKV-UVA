"""
Pre-RoPE K+V Multi-Head Lookahead Router & Unsupervised grad_kv Distillation Loss.

Key design choices:
  1. Pre-RoPE K + V block summaries avoid RoPE phase drift across positions,
     enabling 2K-6K trained routers to extrapolate cleanly to 32K-1M.
  2. Lightweight multi-head MLP dual-tower (default 4 heads x 64 dim = 256)
     with max-pooling over heads so specialized heads trigger retrieval.
  3. Unsupervised first-order Taylor gradient attribution (grad_kv = |dL/dK*K| + |dL/dV*V|)
     derived purely from standard LM next-token CE loss in O(S) memory (no SxS attn matrix).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * (
            x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        ).to(x.dtype)


class LookaheadBlockIndexer(nn.Module):
    """Multi-head MLP router operating on pre-RoPE K + V block summaries."""

    def __init__(
        self,
        hidden_size: int,
        num_kv_heads: int,
        head_dim: int,
        block_size: int = 16,
        route_heads: int = 4,
        route_head_dim: int = 64,
    ):
        super().__init__()
        self.block_size = block_size
        self.route_heads = route_heads
        self.route_head_dim = route_head_dim
        self.index_dim = route_heads * route_head_dim
        kv_flat = num_kv_heads * head_dim

        # Input features: [k_mean, k_amax, v_mean, v_amax] -> 4 * kv_flat
        self.key_norm = RMSNorm(kv_flat * 4)
        self.key_fc1 = nn.Linear(kv_flat * 4, self.index_dim, bias=False)
        self.key_fc2 = nn.Linear(self.index_dim, self.index_dim, bias=False)

        self.q_norm = RMSNorm(hidden_size)
        self.q_fc1 = nn.Linear(hidden_size, self.index_dim, bias=False)
        self.q_fc2 = nn.Linear(self.index_dim, self.index_dim, bias=False)

        for lin in (self.key_fc1, self.key_fc2, self.q_fc1, self.q_fc2):
            nn.init.normal_(lin.weight, std=0.04)

    def build_block_index(self, k_raw_bhsd: torch.Tensor, v_bhsd: torch.Tensor):
        """k_raw_bhsd, v_bhsd: [B, Hkv, S, D] -> [B, nb, H_r, D_r] for full blocks."""
        B, H, S, D = k_raw_bhsd.shape
        bs = self.block_size
        nb = S // bs
        if nb == 0:
            return None
        kr = k_raw_bhsd[:, :, :nb * bs, :].transpose(1, 2).reshape(B, nb, bs, H * D)
        vr = v_bhsd[:, :, :nb * bs, :].transpose(1, 2).reshape(B, nb, bs, H * D)
        feat = torch.cat([kr.mean(2), kr.amax(2), vr.mean(2), vr.amax(2)], dim=-1)
        feat = feat.to(self.key_fc1.weight.dtype)
        x = self.key_fc2(F.silu(self.key_fc1(self.key_norm(feat))))
        return x.view(B, nb, self.route_heads, self.route_head_dim)

    def predict_scores(
        self, h: torch.Tensor, block_index: torch.Tensor, fast_bf16: bool = False
    ) -> torch.Tensor:
        """h: [B, Sq, H], block_index: [B, nb, H_r, D_r] -> scores [B, Sq, nb]."""
        B, Sq, _ = h.shape
        h_cast = h.to(self.q_fc1.weight.dtype)
        q = self.q_fc2(F.silu(self.q_fc1(self.q_norm(h_cast))))
        q = q.view(B, Sq, self.route_heads, self.route_head_dim)
        if fast_bf16:
            q_t = q.transpose(1, 2).to(block_index.dtype)
            k_t = block_index.permute(0, 2, 3, 1)
            sc = torch.matmul(q_t, k_t) * (1.0 / math.sqrt(self.route_head_dim))
        else:
            q_t = q.transpose(1, 2).float()
            k_t = block_index.permute(0, 2, 3, 1).float()
            sc = torch.matmul(q_t, k_t) / math.sqrt(self.route_head_dim)
        return sc.amax(dim=1)  # [B, Sq, nb]


def compute_grad_kv_route_loss(
    pred_scores: torch.Tensor,
    grad_kv_imp: torch.Tensor,
    sink: int = 2,
    local: int = 4,
    pos_k: int = 4,
    neg_skip: int = 16,
    tau: float = 0.5,
    margin: float = 1.5,
) -> torch.Tensor:
    """
    Unsupervised distillation loss from per-layer grad_kv block attribution.
      pred_scores: [B, Sq, nb]
      grad_kv_imp: [B, nb]
    """
    B, Sq, nb = pred_scores.shape
    valid_end = nb - local
    if valid_end <= sink + pos_k:
        return pred_scores.new_tensor(0.0)

    rem_pred = pred_scores[:, :, sink:valid_end]     # [B, Sq, R]
    rem_imp = grad_kv_imp[:, sink:valid_end].float() # [B, R]
    R = rem_imp.shape[-1]

    # Log-compressed normalized teacher distribution (robust to 1000x spikes)
    med = rem_imp.median(dim=-1, keepdim=True).values.clamp_min(1e-8)
    ratio = torch.log1p(rem_imp / med)
    teacher_prob = torch.softmax(ratio / tau, dim=-1).unsqueeze(1).expand(B, Sq, R)

    # 1) Listwise KL divergence
    kl = F.kl_div(F.log_softmax(rem_pred, dim=-1), teacher_prob, reduction="none").sum(dim=-1).mean()

    # 2) Top-pos_k vs hard-negative margin loss
    ek_pos = min(pos_k, R)
    sorted_idx = rem_imp.argsort(dim=-1, descending=True)
    pos_idx = sorted_idx[:, :ek_pos]
    neg_start = min(max(neg_skip, ek_pos), R - 1)
    neg_idx = sorted_idx[:, neg_start:]

    pos_scores = rem_pred.gather(-1, pos_idx.unsqueeze(1).expand(B, Sq, ek_pos))
    neg_scores = rem_pred.gather(-1, neg_idx.unsqueeze(1).expand(B, Sq, neg_idx.shape[-1]))

    top1_pos = pos_scores[:, :, :1]
    hard_neg = neg_scores.amax(dim=-1, keepdim=True)
    rank_loss = F.softplus(margin - (top1_pos - hard_neg)).mean()

    k_hneg = min(8, neg_scores.shape[-1])
    hard_neg_mean = neg_scores.topk(k_hneg, dim=-1).values.mean(dim=-1)
    group_margin = F.softplus(margin - (pos_scores.mean(dim=-1) - hard_neg_mean)).mean()

    return kl + 1.0 * rank_loss + 0.5 * group_margin
