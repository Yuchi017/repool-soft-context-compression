"""Query-aware allocation on top of PRE-COMPUTED, query-agnostic soft compression (2026-12-01).

Offline (once per passage, no query):  compressor (bidirectional LoRA encoder) -> token states h -> mean-pool pairs
  -> store r2 vectors v2 [ceil(n/2), d] + their token counts. Mean of means is exact, so ANY chunk count k <= n/2 can be
  rebuilt from v2 by a length-weighted merge (no model pass).
Query time:  QueryReranker (tiny: question embeddings x stored v2, 2 cross-attention layers) -> one score per passage
  -> allocate(): AdaMem rule, softmax(z / tau) x budget, largest-remainder rounding, k_i in [k_min, k_max]
  -> merge_r2() per passage -> len_emb + connector -> decoder.
Nothing here re-runs the backbone on the passages at query time (OSCAR / AdaMem do: one compressor pass per (q, d)).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def store_r2(h, n):
    """h: [n, d] token states of one passage -> (v2 [m, d], cnt [m]) mean over consecutive pairs (last may be single)."""
    m = (n + 1) // 2
    pad = torch.cat([h[:n], h.new_zeros(2 * m - n, h.shape[1])], 0).view(m, 2, -1).sum(1)
    cnt = torch.full((m,), 2.0, device=h.device)
    if n % 2:
        cnt[-1] = 1.0
    return pad / cnt[:, None].to(h.dtype), cnt


def merge_r2(v2, cnt, k):
    """Length-weighted merge of stored r2 vectors into k near-even chunks (exact mean pooling over the covered tokens).
    Returns (vectors [k, d], token lengths [k])."""
    m = v2.shape[0]; k = max(1, min(k, m))
    edges = torch.linspace(0, m, k + 1, device=v2.device).round().long()
    gid = torch.bucketize(torch.arange(m, device=v2.device), edges[1:-1], right=True)
    w = torch.zeros(k, m, device=v2.device, dtype=v2.dtype).index_put_((gid, torch.arange(m, device=v2.device)), cnt.to(v2.dtype))
    lens = w.sum(1)
    return (w @ v2) / lens[:, None], lens


def allocate(scores, budget, tau=1.0, k_min=1, k_max=None, prior=None, zscore=True):
    """AdaMem allocation: standardise scores in the pool, B * softmax(z / tau), largest remainder, then clamp to
    [k_min, k_max] and repair the sum. scores [K] -> int list [K] summing to budget."""
    scores = scores.detach().float().cpu()  # integer bookkeeping on CPU (12-03 fix: caps were on CPU, scores on GPU)
    K = scores.numel(); z = (scores - scores.mean()) / (scores.std(unbiased=False) + 1e-6)
    if not zscore:  # 12-03 raw scores: all-equal scores = uniform, the SHARPNESS of the allocation is whatever the scorer learned
        z = scores - scores.mean()
    # k_max: int, or a per-unit list (12-03: a unit cannot take more vectors than it stores, e.g. ceil(n/2) at r2; the
    # excess is redistributed to the others in proportion to their share instead of being lost)
    cap = torch.tensor(k_max if isinstance(k_max, (list, tuple)) else [k_max or budget] * K, dtype=torch.long)
    budget = min(budget, int(cap.sum()))
    # prior (12-03, longer units should get more): softmax(z / tau + log prior). With the unit lengths as prior, equal
    # scores give every unit the SAME pooling ratio (= fixed chunks), and the score scales a unit's vectors-per-token.
    share = budget * F.softmax(z / tau + (torch.tensor(prior, dtype=torch.float32).clamp(min=1e-6).log() if prior is not None else 0.0), 0)
    for _ in range(K):  # water-filling: clip at the caps, give the excess to the uncapped units by their share
        over = share > cap
        if not over.any():
            break
        excess = float((share - cap.float())[over].sum()); share[over] = cap[over].float()
        free = ~over & (share < cap.float())
        if not free.any():
            break
        share[free] += excess * share[free] / share[free].sum().clamp(min=1e-9)
    k = share.floor().long().clamp(max=cap); rem = int(budget - k.sum())
    if rem > 0:
        order = torch.argsort(share - k.float(), descending=True)
        for i in order.tolist():
            if rem == 0:
                break
            if k[i] < cap[i]:
                k[i] += 1; rem -= 1
    k = torch.maximum(k, torch.full_like(k, k_min)).minimum(cap)
    while int(k.sum()) > budget:  # repair after the floor: take from the largest k above k_min
        cand = (k > k_min).nonzero().squeeze(1); k[cand[torch.argmin(share[cand] - k[cand].float())]] -= 1
    while int(k.sum()) < budget:
        cand = (k < cap).nonzero().squeeze(1)
        if cand.numel() == 0:
            break
        k[cand[torch.argmax(share[cand] - k[cand].float())]] += 1
    return k.tolist()


class QueryReranker(nn.Module):
    """Tiny query-aware scorer over stored passage vectors. Question = backbone token embeddings (no backbone pass).
    Passage vectors attend to the question (cross-attention, linear in passage length), FFN, per-vector score;
    passage score = logsumexp over its vectors (one strongly relevant span is enough). ~ (2 layers x dim 512)."""

    def __init__(self, d_model, dim=512, layers=2, heads=8):
        super().__init__()
        self.q_in, self.p_in = nn.Linear(d_model, dim), nn.Linear(d_model, dim)
        self.q_self = nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout=0.0, batch_first=True, norm_first=True)
        self.cross = nn.ModuleList(nn.MultiheadAttention(dim, heads, batch_first=True) for _ in range(layers))
        self.ffn = nn.ModuleList(nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim)) for _ in range(layers))
        self.norm = nn.ModuleList(nn.LayerNorm(dim) for _ in range(layers))
        self.out = nn.Linear(dim, 1)

    def forward(self, q_emb, p_vecs, p_mask):
        """q_emb [1, Lq, D]; p_vecs [K, M, D] stored r2 vectors (padded); p_mask [K, M] True = real.
        Returns passage scores [K] and per-vector scores [K, M]."""
        q = self.q_self(self.q_in(q_emb))                       # [1, Lq, dim]
        x = self.p_in(p_vecs); K = x.shape[0]; qk = q.expand(K, -1, -1)
        for att, ffn, nm in zip(self.cross, self.ffn, self.norm):
            x = x + att(nm(x), qk, qk, need_weights=False)[0]
            x = x + ffn(x)
        s = self.out(x).squeeze(-1).masked_fill(~p_mask, float("-inf"))
        return torch.logsumexp(s, 1), s
