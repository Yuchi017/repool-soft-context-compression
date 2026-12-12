"""MiniLM-architecture allocator (2026-12-03, question read by the decoder).
One BERT-style encoder (MiniLM-L6-H384: 6 layers, 384 dim, 22M) over ONE sequence:
    [CLS] question tokens [SEP]  unit_1 (C vectors)  unit_2 (C vectors) ...
  units    = stored compressed vectors (C per unit, query-agnostic), LayerNorm + Linear(D -> 384)  (the only new input layer)
  question = q_src "text": MiniLM's own word embeddings of the question (BERT tokenizer, ~1 ms)
             q_src "dec" : the reader DECODER's hidden states of the prompt prefix up to the first vector (the question is
                           first in the prompt, so at inference these states come from the prefill the decoder does anyway:
                           zero extra cost); learnable mix over layers, LayerNorm + Linear(D -> 384)
             q_src "comp": compressor states of the question (the old SetAllocator input; one extra 3B pass)
  positions: question 0..Tq; EVERY unit reuses the same C positions after the question (no order between units);
             a unit-index embedding tells the units apart, indices permuted at random in training (set, not list)
  attention: full = set-aware (units see each other); independent = each unit sees itself + the question (cross-encoder ablation)
  output   : one score per unit (mean of its C tokens -> Linear). Same call as SetAllocator: forward(f, q, s) -> [B, K]
init: "" = random weights with the MiniLM shape; else a BERT-style checkpoint (nreimers/MiniLM-L6-H384-uncased = generic,
      cross-encoder/ms-marco-MiniLM-L6-v2 = reranker weights; the ablation for "does the init make it a retriever")."""
import torch
import torch.nn as nn

SHAPE = dict(hidden_size=384, num_hidden_layers=6, num_attention_heads=12, intermediate_size=1536, vocab_size=30522, max_position_embeddings=512)
TOK = "cross-encoder/ms-marco-MiniLM-L6-v2"  # bert-base-uncased vocabulary, shared by every MiniLM-L6-H384 checkpoint


def make_proj(D, d, proj="linear"):
    """12-11 (is the vector-reader gap the input projector?): linear = LayerNorm + Linear (default, as before);
    mlp = LayerNorm + Linear(D, 4d) + GELU + Linear(4d, d), like the reader's own MLP connector."""
    if proj == "mlp":
        return nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    return nn.Sequential(nn.LayerNorm(D), nn.Linear(D, d))


class MiniLMAllocator(nn.Module):
    no_ce = True; independent = False

    def __init__(self, D, init="", q_src="text", n_layers_dec=0, kmax=512, share=False, proj="linear"):
        super().__init__()
        from transformers import BertConfig, BertModel
        self.bert = BertModel.from_pretrained(init, add_pooling_layer=False) if init else BertModel(BertConfig(**SHAPE), add_pooling_layer=False)
        d = self.bert.config.hidden_size; self.q_src = q_src
        self.u_inp = make_proj(D, d, proj); self.unit = nn.Embedding(kmax, d); nn.init.normal_(self.unit.weight, std=0.02)
        if q_src != "text":  # question arrives as LLM states: its own input layer (not shared with the units)
            # share (12-03): the question goes through the SAME projection as the units, so "similar LLM states" stay similar
            # inside the allocator from the first step (two separate random projections would have to be aligned by training)
            self.q_inp = self.u_inp if share else nn.Sequential(nn.LayerNorm(D), nn.Linear(D, d))
        if q_src == "dec":  # which decoder layer to read is learned (softmax over layers, uniform at start)
            self.lmix = nn.Parameter(torch.zeros(n_layers_dec))
        self.head = nn.Linear(d, 1); nn.init.normal_(self.head.weight, std=0.02); nn.init.zeros_(self.head.bias)
        self.tau_head = None; self.tau_logits = None  # 12-04 add_tau_head(n): per-question concentration, see below

    def add_tau_head(self, n):
        """12-04 (can the temperature be trained?). A separate per-QUESTION concentration head: logits over n temperature
        multipliers, from the [CLS] state (which has attended to the question and every unit) + three statistics of the unit
        scores. Zero-initialised = uniform over the multipliers. The ranking (unit scores) is not touched by it."""
        self.tau_head = nn.Linear(self.head.in_features + 3, n).to(self.head.weight.device); nn.init.zeros_(self.tau_head.weight); nn.init.zeros_(self.tau_head.bias)

    def forward(self, f, q, s=None, lens=None):
        """f [B, K, C, D] unit vectors; q = LongTensor [B, Tq] (text: BERT ids, with [CLS] .. [SEP]) | [B, Tq, D] (comp) |
        [B, L, Tq, D] (dec: every decoder layer) -> scores [B, K].
        lens [K] (12-03, no pooling before the allocation): f holds every unit's TOKEN states, right-padded to C;
        only the first lens[k] of unit k are real (padding masked out of the attention and of the unit mean)."""
        B, K, C, _ = f.shape; dev = f.device; emb = self.bert.embeddings
        if q.dtype == torch.long:
            qe = emb.word_embeddings(q)
        else:
            if q.dim() == 4:
                q = (torch.softmax(self.lmix, 0)[None, :, None, None] * q).sum(1)
            cls = emb.word_embeddings(torch.tensor([[101]], device=dev)).expand(B, -1, -1); sep = emb.word_embeddings(torch.tensor([[102]], device=dev)).expand(B, -1, -1)
            qe = torch.cat([cls, self.q_inp(q), sep], 1)
        Tq = qe.shape[1]
        ui = torch.randperm(self.unit.num_embeddings, device=dev)[:K] if self.training else torch.arange(K, device=dev)
        ue = self.u_inp(f) + self.unit(ui)[None, :, None]
        x = torch.cat([qe, ue.reshape(B, K * C, -1)], 1)
        pos = torch.cat([torch.arange(Tq, device=dev), (Tq + torch.arange(C, device=dev)).repeat(K)])[None].expand(B, -1)
        typ = torch.cat([torch.zeros(Tq, dtype=torch.long, device=dev), torch.ones(K * C, dtype=torch.long, device=dev)])[None].expand(B, -1)
        real = torch.ones(K, C, dtype=torch.bool, device=dev) if lens is None else torch.arange(C, device=dev)[None] < torch.as_tensor(lens, device=dev)[:, None]
        keep = torch.cat([torch.ones(Tq, dtype=torch.bool, device=dev), real.reshape(-1)])
        am = keep.long()[None].expand(B, -1)
        if self.independent:
            g = torch.cat([torch.full((Tq,), -1, device=dev), torch.arange(K, device=dev).repeat_interleave(C)])
            am = (((g[:, None] == g[None, :]) | (g[None, :] == -1)) & keep[None, :] | torch.eye(len(g), dtype=torch.bool, device=dev))[None, None].expand(B, 1, -1, -1)  # 4-D bool [B, 1, query, key]
        y = self.bert(inputs_embeds=x, position_ids=pos, token_type_ids=typ, attention_mask=am).last_hidden_state
        cls = y[:, 0]
        y = y[:, Tq:].reshape(B, K, C, -1); w = real[None, :, :, None].to(y.dtype)
        sc = self.head((y * w).sum(2) / w.sum(2).clamp(min=1)).squeeze(-1)
        if self.tau_head is not None:
            d = sc.detach().float(); top = d.topk(min(2, K), 1).values
            st = torch.stack([d.std(1), top[:, 0] - top[:, -1], top[:, 0] - d.mean(1)], 1)
            self.tau_logits = self.tau_head(torch.cat([cls.detach().float(), st], 1).to(self.tau_head.weight.dtype))
        return sc


if __name__ == "__main__":  # shape / permutation check on CPU
    torch.manual_seed(0)
    for src in ("text", "dec", "comp"):
        net = MiniLMAllocator(64, q_src=src, n_layers_dec=5).eval(); f = torch.randn(2, 7, 4, 64)
        q = torch.randint(1000, 2000, (2, 9)) if src == "text" else (torch.randn(2, 5, 9, 64) if src == "dec" else torch.randn(2, 9, 64))
        ln = [4, 2, 4, 3, 4, 1, 4]; a = net(f, q, lens=ln); fp = f.clone(); fp[:, 1, 2:] += 5; assert torch.allclose(a, net(fp, q, lens=ln), atol=1e-5), "padding leaks"
        net.independent = True; b = net(f, q, lens=ln); f2 = f.clone(); f2[:, 3] += 1; c = net(f2, q, lens=ln)
        print(src, tuple(a.shape), "params %.1fM" % (sum(p.numel() for p in net.parameters()) / 1e6),
              "| independent: other units unchanged when unit 3 changes:", bool(torch.allclose(b[:, :3], c[:, :3], atol=1e-5)))
