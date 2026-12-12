"""CompressRAG: soft context compression with one backbone and two LoRA adapters.

    context + <MEM>x8 --[backbone + "compressor" LoRA]--> hidden states at the <MEM> positions
                       --[MLP connector]--> 8 vectors
    prompt with <MEM>x8 placeholders, replaced by the 8 vectors --[backbone + "decoder" LoRA]--> answer

Same compressor / connector / decoder split as naver/pisco (github.com/naver/pisco); the compressor and the
decoder share one backbone (as in the released PISCO models), so an 8B model fits on one GPU.
connector="mlp" (default, as in naver/pisco and OSCAR) keeps the option of different compressor / decoder
models later; connector="none" feeds the hidden states directly, as in the released PISCO models.

What can be trained (set_trainable):
  compressor side : "compressor" LoRA + the <MEM> embedding row (trainable_token_indices) + connector
  decoder side    : "decoder" LoRA
(The decoder adapter also gets a <MEM> row, only because PEFT needs it to save multi-adapter models; it is
always frozen at zero, and the decoder's <MEM> embeddings are replaced by the compressed vectors anyway.)
LoRA starts with B = 0, so a decoder whose LoRA is never trained is exactly the original backbone.
compress=False builds a plain RAG model (decoder LoRA only, reads the context as text).

pool=True (product/, 2026-11-13; Feldman & Artzi 2025, arXiv 2510.20797): no <MEM> tokens in the compressor input;
the compressor's last hidden states over the passage tokens are split into n_mem contiguous, nearly equal chunks
and each chunk is mean-pooled, then the connector. n_mem can then be chosen per call (any number of vectors from
one model); training samples it per batch (Collator ks).
bidir (product/): the compressor pass is not causal; full-attention backbones only (not Qwen3.5's Gated DeltaNet layers).
  "full" (or True, older checkpoints): every real token sees every real token (as Feldman & Artzi do).
  "prefix" (2026-11-14): passage tokens see only the passage (bidirectionally), <MEM> tokens see the whole passage and
  all <MEM> tokens. The passage states are then the same function as in a bidirectional pool model, so token vs pool
  differs only in how the vectors are read out. Pool models have no <MEM> tokens: "prefix" = "full".
Nested (product/, 2026-11-13; Matryoshka-style, train.py --nested_ks): a causal <MEM> model whose first k vectors
are trained to be usable on their own; loss = mean over k of the loss with the first k vectors. No model change:
appending k <MEM> tokens gives the k-prefix (compress), so qa_eval / refine_dump --n_mem k read a prefix.
train.py --nested_weights (2026-11-15): loss = sum_k w_k x mean loss with the first k vectors (default: token mean over
all rows, about equal weights); larger w for small k keeps the first vectors a usable summary on their own.
ratio (pool models, product/, 2026-11-17): fixed compression ratio instead of a fixed number of vectors: a passage of
L tokens gets ceil(L / ratio) chunk means (CompressRAG.ratio_ks; the Collator puts as many <MEM> placeholders per row),
so passages of any length (up to data.MAX_CONTEXT_TOKENS_RATIO) are compressed at the same rate. compress() then
returns the vectors flat, [sum of k, hidden], in row order (decoder_embeds scatters them row by row).
layer_mix (pool models, product/, 2026-11-16): pool a learned scalar mix of all hidden-state layers instead of the last
  one (ELMo; Tenney et al. 2019): h = gamma * sum_l softmax(w)_l * LayerNorm(h_l) over the L + 1 hidden states
  (embeddings, every layer). Each layer is normalized first (no affine) so that w measures usefulness, not scale.
  w starts uniform; LayerMix.weights() reads the learned layer weights. Saved as mixer.pt.
pool_pos (ratio models, product/, 2026-11-18): order-aware pooling. A plain chunk mean ignores the order of the tokens
  inside a chunk (error analysis of exp 4b: "William Truefelt" -> "True William", "Awake and Alive" -> "Alive and
  Awake"). With pool_pos each position i inside a chunk has its own per-dimension weight vector:
  vector = mean_i(pos_w[i] * h_i). pos_w starts at 1 (= the plain mean, so any mean-pool checkpoint loads unchanged).
  Saved as pool_pos.pt.
frag (ratio models, product/, 2026-11-18): fragment-aware chunks. Words the tokenizer splits into >= frag tokens (rare
  names, codes, numbers) get chunks of their own (ceil(n / ratio) of them); the other tokens are pooled ratio at a time
  as before. Needs only the token ids (CompressRAG.row_chunks; the Collator uses the same rule), no entity detection.
  About +15-23% vectors on the test sets at ratio 5, frag 3.
"""
import math
import json
import os

import torch
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from peft.utils import load_peft_weights
import torch.nn.functional as F
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

MEM = "<MEM>"
ADAPTERS = ("compressor", "decoder")


def _ratio_value(ratio_k):
    """Batch ratio from the Collator's ratio_k tensor: an int when integral (fixed ratios), else a float."""
    r = round(float(ratio_k.flatten()[0]), 4)
    return int(r) if r.is_integer() else r


class LayerMix(nn.Module):
    """Learned scalar mix of the compressor's hidden-state layers (see the module docstring, layer_mix)."""

    def __init__(self, n):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(n))
        self.gamma = nn.Parameter(torch.ones(()))

    def forward(self, hidden_states):
        p = torch.softmax(self.w.float(), 0)
        out = 0
        for pl, h in zip(p, hidden_states):
            out = out + pl * F.layer_norm(h.float(), h.shape[-1:])
        return (self.gamma.float() * out).to(hidden_states[-1].dtype)

    def weights(self):
        return torch.softmax(self.w.detach().float(), 0).tolist()


class CompressRAG(nn.Module):
    def __init__(self, backbone: str, compress: bool = True, n_mem: int = 8, lora_r: int = 64,
                 connector: str = "mlp", connector_hidden: int = 4096, n_key_mem: int = 0, key_aux_weight: float = 0.5,
                 pool: bool = False, bidir=False, layer_mix: bool = False, ratio: int = 0, pool_pos: bool = False, pool_attn: int = 0,
                 frag: int = 0, len_emb: int = 0, pool_lookahead: int = 0, pool_anchor: bool = False, router: bool = False,
                 comp_layers: int = 0, reader_backbone: str = ""):
        """n_key_mem > 0: the last n_key_mem of the n_mem vectors are reserved for the passage's digit strings
        (see data.key_numbers); training adds key_aux_weight x the loss of listing them from those vectors alone."""
        super().__init__()
        assert connector in ("mlp", "none") and 0 <= n_key_mem < n_mem
        self.cfg = dict(backbone=backbone, compress=compress, n_mem=n_mem, lora_r=lora_r,
                        connector=connector, connector_hidden=connector_hidden)
        # 12-11: reader_backbone = a separate, larger reader (e.g. Llama-3.1-8B)
        # reading the vectors of the `backbone` compressor (e.g. Llama-3.2-3B). self.model is then the READER (adapter "decoder") and
        # self.cmodel the COMPRESSOR (adapter "compressor"); the connector maps compressor hidden -> reader hidden. Both must share the
        # tokenizer vocabulary (Llama-3.x do). In this mode the connector trains with the decoder, so --freeze_enc keeps the store valid.
        self.dual = bool(reader_backbone)
        if self.dual:
            self.cfg.update(reader_backbone=reader_backbone)
        if n_key_mem:
            self.cfg.update(n_key_mem=n_key_mem, key_aux_weight=key_aux_weight)
        assert not (pool and n_key_mem)
        bidir = "full" if bidir is True else bidir or False
        assert bidir in (False, "full", "prefix", "block")  # block (11-30): bidirectional inside a pooled chunk, causal across chunks
        self.pool, self.bidir = pool, bidir
        if pool:
            self.cfg.update(pool=True)
        if bidir:
            self.cfg.update(bidir=bidir)
        self.pool_lookahead = pool_lookahead  # 11-30: chunk j pools states a..b+lookahead (end tokens get more exposure)
        if pool_lookahead:
            self.cfg.update(pool_lookahead=pool_lookahead)
        self.router_on = router  # 11-30: H-Net-style learned boundaries (cosine of adjacent states), fixed budget
        if router:
            self.cfg.update(router=True)
        self.pool_anchor = pool_anchor  # 11-30: vector = chunk mean + A h_first (A zero-init; an order anchor for the decoder)
        if pool_anchor:
            self.cfg.update(pool_anchor=True)
        self.comp_layers = comp_layers  # 12-09: >0 = the compressor runs only the first comp_layers layers (light OSCAR-style); decoder uses all
        if comp_layers:
            self.cfg.update(comp_layers=comp_layers)
        assert not layer_mix or pool, "layer_mix is for pool models"
        self.layer_mix = layer_mix
        if layer_mix:
            self.cfg.update(layer_mix=True)
        assert not ratio or pool, "ratio is for pool models"
        self.ratio = ratio
        if ratio:
            self.cfg.update(ratio=ratio)
        assert not (pool_pos or frag) or ratio, "pool_pos / frag are for ratio models"
        self.pool_pos, self.frag = pool_pos, frag
        if pool_pos:
            self.cfg.update(pool_pos=True)
        if frag:
            self.cfg.update(frag=frag)
        # len_emb (stage 3, residual allocation, 2026-11-26): chunks of 1..len_emb tokens; a learned vector per chunk
        # length is added to the pooled state before the connector (zero init = plain mean pooling)
        assert not len_emb or ratio, "len_emb is for ratio models"
        self.len_emb_max = len_emb
        if len_emb:
            self.cfg.update(len_emb=len_emb)
        # pool_attn (2026-11-28): learned weights inside a chunk = softmax(a[distance from start] + b[distance from end]
        # + u . h); zero init = plain mean pooling; any chunk size (positions clamp at pool_attn - 1)
        self.pool_attn = pool_attn
        if pool_attn:
            self.cfg.update(pool_attn=pool_attn)
        self.compress_ctx, self.n_mem = compress, n_mem
        self.n_key_mem, self.key_aux_weight = n_key_mem, key_aux_weight
        self.recon_weight = 0.0  # set by scripts/train.py --recon_weight (qa training only, not saved)
        self.nest_weights = None  # {k: weight}, set by scripts/train.py --nested_weights (training only, not saved)

        self.tok = AutoTokenizer.from_pretrained(backbone)
        self.tok.add_special_tokens({"additional_special_tokens": [MEM]})
        self.mem_id = self.tok.convert_tokens_to_ids(MEM)
        if self.tok.pad_token is None:
            self.tok.pad_token = "<|finetune_right_pad_id|>" if "<|finetune_right_pad_id|>" in self.tok.get_vocab() \
                else self.tok.eos_token

        base = AutoModelForCausalLM.from_pretrained(backbone, dtype=torch.bfloat16, attn_implementation="sdpa")
        base.resize_token_embeddings(len(self.tok))
        lora = dict(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.05, target_modules="all-linear",
                    task_type="CAUSAL_LM", trainable_token_indices={"embed_tokens": [self.mem_id]})
        if self.dual:
            rtok = AutoTokenizer.from_pretrained(reader_backbone)
            assert rtok.get_vocab() == AutoTokenizer.from_pretrained(backbone).get_vocab(), "compressor and reader must share the vocabulary"
            rbase = AutoModelForCausalLM.from_pretrained(reader_backbone, dtype=torch.bfloat16, attn_implementation="sdpa")
            rbase.resize_token_embeddings(len(self.tok))
            self.model = get_peft_model(rbase, LoraConfig(**lora), adapter_name="decoder")
            self.cmodel = get_peft_model(base, LoraConfig(**lora), adapter_name="compressor")
        else:
            self.model = get_peft_model(base, LoraConfig(**lora), adapter_name="decoder")
            self.cmodel = None
        if compress:
            if not self.dual:
                self.model.add_adapter("compressor", LoraConfig(**lora))
            h = base.config.hidden_size; h_out = self.model.config.hidden_size  # = h unless dual
            self.connector = (nn.Sequential(nn.Linear(h, connector_hidden), nn.ReLU(), nn.Linear(connector_hidden, h_out))
                              if connector == "mlp" else nn.Identity()).to(torch.bfloat16)
            if layer_mix:
                self.mixer = LayerMix(base.config.num_hidden_layers + 1)  # fp32 parameters
            if router:  # fp32, identity start = raw cosine of adjacent states
                self.r_q = nn.Linear(h, h, bias=False); self.r_k = nn.Linear(h, h, bias=False)
                nn.init.eye_(self.r_q.weight); nn.init.eye_(self.r_k.weight)
            if pool_anchor:  # fp32, zero = plain mean
                self.anchor = nn.Linear(h, h, bias=False); nn.init.zeros_(self.anchor.weight)
            if pool_pos:  # chunks are at most `ratio` tokens long (row_chunks); fp32, starts as the plain mean
                self.pos_w = nn.Parameter(torch.ones(ratio, h))
            if len_emb:  # fp32, index = chunk length (0 unused)
                self.len_w = nn.Parameter(torch.zeros(len_emb + 1, h))
            if pool_attn:  # fp32
                self.pa_pos = nn.Parameter(torch.zeros(2, pool_attn)); self.pa_u = nn.Parameter(torch.zeros(h))
        if frag:  # token id -> starts a new word (leading space / newline, or not a letter / digit piece)
            starts = [not t or t[0] in "\u0120\u010a\u0109" or not t[0].isalnum()
                      for t in self.tok.convert_ids_to_tokens(list(range(len(self.tok))))]
            self._word_start = starts
        self.set_trainable(compressor=False, decoder=False)

    # ----- what is trained -----------------------------------------------------------------------------
    def set_trainable(self, compressor: bool, decoder: bool):
        self.trainable = {"compressor": compressor and self.compress_ctx, "decoder": decoder}
        self._apply_trainable()

    def _apply_trainable(self):
        # PEFT's set_adapter() flips requires_grad, so this is re-applied after every adapter switch
        for name, p in list(self.model.named_parameters()) + (list(self.cmodel.named_parameters()) if self.cmodel is not None else []):
            parts = name.split(".")
            owner = next((a for a in ADAPTERS if a in parts), None)
            decoder_mem_row = owner == "decoder" and "trainable_tokens_delta" in parts  # always frozen (see top)
            p.requires_grad = bool(owner) and self.trainable[owner] and not decoder_mem_row
        if self.compress_ctx:
            for p in self.connector.parameters():  # dual: the connector belongs to the (new) reader side
                p.requires_grad = self.trainable["decoder" if self.dual else "compressor"]
            if self.layer_mix:
                for p in self.mixer.parameters():
                    p.requires_grad = self.trainable["compressor"]
            if self.pool_pos:
                self.pos_w.requires_grad = self.trainable["compressor"]
            if self.pool_anchor:
                self.anchor.weight.requires_grad = self.trainable["compressor"]
            if self.router_on:
                self.r_q.weight.requires_grad = self.trainable["compressor"]; self.r_k.weight.requires_grad = self.trainable["compressor"]
            if self.len_emb_max:
                self.len_w.requires_grad = self.trainable["compressor"]
            if self.pool_attn:
                self.pa_pos.requires_grad = self.trainable["compressor"]; self.pa_u.requires_grad = self.trainable["compressor"]

    def _use(self, adapter: str):
        if not self.dual:  # dual: each model holds a single adapter, always active
            self.model.set_adapter(adapter)
        self._apply_trainable()

    @property
    def cm(self):
        """The model that runs the compressor pass (the shared backbone, or the separate compressor in dual mode)."""
        return self.cmodel if self.cmodel is not None else self.model

    # ----- compression and decoding ------------------------------------------------------------------
    def encode(self, ids, mask):
        """Compressor hidden states [batch, seq, hidden] (layer-mixed or last layer), with grad when training.
        Gradient checkpointing is switched off here: its recomputation runs during backward, when the decoder
        adapter is active, and would recompute the compressor pass with the wrong adapter."""
        self._use("compressor")
        # the flag lives on the model (transformers 4) or on every decoder layer (transformers 5)
        flagged = [m for m in self.cm.modules() if getattr(m, "gradient_checkpointing", False)]
        for m in flagged:
            m.gradient_checkpointing = False
        ck = int(os.environ.get("ENC_CKPT", 0))  # 12-10 (Qwen3-4B AdaMem OOM): checkpoint the compressor pass in chunks of ck rows
        try:
            if ck and torch.is_grad_enabled() and ids.size(0) > ck:
                from torch.utils.checkpoint import checkpoint
                h = torch.cat([checkpoint(self._encode_ckpt, ids[i:i + ck], mask[i:i + ck], use_reentrant=False)
                               for i in range(0, ids.size(0), ck)], 0)
            else:
                h = self._encode_raw(ids, mask)
        finally:
            for m in flagged:
                m.gradient_checkpointing = True
        return h

    def _encode_ckpt(self, ids, mask):
        """Recomputed during backward, when the decoder adapter is active: switch to the compressor and back."""
        prev = self.cm.active_adapter
        prev = prev[0] if isinstance(prev, (list, tuple)) else prev
        self._use("compressor")
        try:
            return self._encode_raw(ids, mask)
        finally:
            if prev != "compressor":
                self._use(prev)

    def _encode_raw(self, ids, mask):
        attn = mask
        if self.bidir == "block":  # causal + every token sees its whole pooled chunk (fixed grid of row_chunks)
            m = mask.bool(); T = ids.size(1)
            cid = torch.full(ids.shape, -1, dtype=torch.long, device=ids.device)
            keep = m & (ids != self.mem_id)
            for r in range(ids.size(0)):
                pos = keep[r].nonzero().squeeze(1); sizes = self.row_chunks(ids[r][keep[r]].tolist())
                cid[r, pos] = torch.repeat_interleave(torch.arange(len(sizes), device=ids.device), torch.tensor(sizes, device=ids.device))
            causal = torch.ones(T, T, dtype=torch.bool, device=ids.device).tril()
            same = (cid[:, :, None] == cid[:, None, :]) & (cid[:, :, None] >= 0)
            attn = ((causal[None] | same) & m[:, :, None] & m[:, None, :]) | torch.eye(T, dtype=torch.bool, device=ids.device)[None]
            attn = attn[:, None]
        elif self.bidir:  # 4-D boolean mask [batch, 1, query, key]; padding rows see only themselves
            m = mask.bool()
            eye = torch.eye(ids.size(1), dtype=torch.bool, device=ids.device)
            attn = m[:, None, :, None] & m[:, None, None, :]
            if self.bidir == "prefix":  # passage queries see passage keys only; <MEM> queries see every real token
                txt = m & (ids != self.mem_id)
                attn = attn & (txt[:, None, None, :] | (ids == self.mem_id)[:, None, :, None])
            attn = attn | eye[None, None]
        stack = None
        if self.comp_layers:  # truncate the decoder stack for the compressor pass only (final norm still applied)
            stack = next(mm for mm in self.cm.modules() if isinstance(getattr(mm, "layers", None), torch.nn.ModuleList)
                         and len(mm.layers) == self.cm.config.num_hidden_layers)
            full = stack.layers; stack.layers = full[: self.comp_layers]
        try:
            hs = self.cm(input_ids=ids, attention_mask=attn, output_hidden_states=True).hidden_states
        finally:
            if stack is not None:
                stack.layers = full
        h = self.mixer(hs) if self.layer_mix else hs[-1]
        if getattr(self, "keep_h", False):  # HyCo2-style selector head reads the per-token states (2026-11-24)
            self._last_h = h.detach()
        return h

    def pool_spans(self, h, ids, mask, spans, weights=None):
        """Stage 3 (2026-11-26): pool given chunks. spans[b] = list of chunks, each a list of passage-token indices
        (positions among the row's real tokens, any sizes, raw-text tokens simply left out); weights[b][i] (optional):
        weighted chunk means -> connector(vectors),
        flat [sum_b len(spans[b]), hidden] in row order (the decoder's <MEM> placeholders, row-major)."""
        keep = mask.bool() & (ids != self.mem_id)
        vecs, lens = [], []
        for b, sp in enumerate(spans):
            x = h[b][keep[b]]
            for c in sp:
                if weights is None and self.pool_attn:
                    vecs.append(self._attn_pool(x[c]))
                elif weights is None:
                    vecs.append(x[c].mean(0))
                else:  # weighted mean (weights[b][i] for passage token i, e.g. CE + floor)
                    w = torch.tensor([weights[b][i] for i in c], device=x.device, dtype=torch.float32)
                    vecs.append(((x[c].float() * w[:, None]).sum(0) / w.sum()).to(x.dtype))
                lens.append(len(c))
        mem = torch.stack(vecs)
        return self.connector(self._add_len(mem, lens))

    def _attn_pool(self, c):
        """c: [z, hidden] -> learned weighted mean (pool_attn)"""
        z = c.size(0); P = self.pool_attn - 1
        j = torch.arange(z, device=c.device)
        lg = self.pa_pos[0][j.clamp(max=P)] + self.pa_pos[1][(z - 1 - j).clamp(max=P)] + c.float() @ self.pa_u
        w = torch.softmax(lg, 0)
        return (c.float() * w[:, None]).sum(0).to(c.dtype)

    def _add_len(self, mem, lens):
        if not self.len_emb_max:
            return mem
        idx = torch.tensor([min(n, self.len_emb_max) for n in lens], device=mem.device)
        return (mem.float() + self.len_w[idx]).to(mem.dtype)

    def compress(self, ids, mask, skip=None):
        """ids: compressor inputs ending with n_mem <MEM> tokens -> (batch, n_mem, hidden)."""
        h = self.encode(ids, mask)
        if self.pool and self.ratio:  # chunks from row_chunks (ceil(L / ratio) of them); flat [sum_b k_b, hidden]
            keep = mask.bool() & (ids != self.mem_id)
            if skip is not None:  # "replace" hints (2026-11-23): these tokens stay raw text, pooled chunks skip them
                keep = keep & ~skip.bool()
            vecs, lens = [], []
            for b in range(ids.size(0)):
                x = h[b][keep[b]]
                sizes = self.row_chunks(ids[b][keep[b]].tolist())
                tab = getattr(self, "span_table", None)  # QA training on precomputed TTO chunkings (11-30)
                if tab is not None and self.training:
                    import zlib as _z
                    sz = tab.get((int(self.ratio), _z.crc32(str(ids[b][keep[b]].tolist()).encode())))
                    self.span_hits = getattr(self, "span_hits", [0, 0]); self.span_hits[1] += 1
                    if sz is not None and sum(sz) == int(x.size(0)) and len(sz) == len(sizes):
                        sizes = list(sz); self.span_hits[0] += 1
                    if self.span_hits[1] % 1000 == 0:
                        print(f"[qa_spans] precomputed chunking used for {self.span_hits[0]}/{self.span_hits[1]} passages", flush=True)
                if getattr(self, "seg_random", False) and self.training:  # QA training with segment-random chunks (11-28)
                    from src.compress.alloc import allocate_segrand
                    import random as _r
                    sp = allocate_segrand(int(x.size(0)), self.ratio, _r, n_vec=len(sizes))
                    sizes = [len(c) for c in sp]
                if getattr(self, "router_on", False) and x.size(0) > 1 and len(sizes) > 1:  # learned boundaries, same budget
                    xf = x.float(); qv = nn.functional.normalize(self.r_q(xf[1:]), dim=-1); kv = nn.functional.normalize(self.r_k(xf[:-1]), dim=-1)
                    p = (1 - (qv * kv).sum(-1)) / 2  # p[t-1] = boundary before token t
                    # windowed choice (11-30 fix: a global top-k collapsed into 1-token chunks + giant ones): boundary j moves
                    # within +- half a chunk of its fixed-grid position, to the most "different" adjacent pair there
                    K_ = len(sizes); n_ = x.size(0); w_ = max(1, int(n_ / K_ / 2)); cl = []; prev = 0
                    for j in range(1, K_):
                        u = round(j * n_ / K_); lo_ = max(prev + 1, u - w_); hi_ = min(n_ - (K_ - j), u + w_)
                        if hi_ < lo_:
                            hi_ = lo_
                        c_ = lo_ + int(torch.argmax(p[lo_ - 1:hi_]).item()); cl.append(c_); prev = c_
                    cut = torch.tensor(cl, device=p.device, dtype=torch.long)
                    e_ = [0] + cut.tolist() + [x.size(0)]
                    conf = torch.cat([p.new_ones(1), p[cut - 1]])
                    for jj in range(len(e_) - 1):
                        v_ = x[e_[jj]:e_[jj + 1]].mean(0).float()
                        v_ = v_ * (1 + conf[jj] - conf[jj].detach())  # straight-through: forward x1, backward d/d confidence
                        vecs.append(v_.to(x.dtype)); lens.append(e_[jj + 1] - e_[jj])
                    self._router_sizes = [e_[jj + 1] - e_[jj] for jj in range(len(e_) - 1)]
                    sizes = []
                if getattr(self, "pool_lookahead", 0):  # chunk j = states of its tokens plus the next pool_lookahead ones
                    import itertools as _it
                    ends = list(_it.accumulate(sizes)); starts = [e - z for e, z in zip(ends, sizes)]
                    for a0, b0 in zip(starts, ends):
                        vecs.append(x[a0:min(b0 + self.pool_lookahead, x.size(0))].mean(0)); lens.append(b0 - a0)
                    sizes = []
                for c in torch.split(x, sizes) if sizes else []:
                    v_ = ((c.float() * self.pos_w[:c.size(0)]).mean(0).to(c.dtype) if self.pool_pos else
                          self._attn_pool(c) if self.pool_attn else c.mean(0))
                    if self.pool_anchor:
                        v_ = (v_.float() + self.anchor(c[0].float())).to(c.dtype)
                    vecs.append(v_)
                    lens.append(c.size(0))
            mem = self._add_len(torch.stack(vecs), lens)
        elif self.pool:
            keep = mask.bool() & (ids != self.mem_id)
            mem = torch.stack([torch.stack([c.mean(0) for c in torch.tensor_split(self._enough(h[b][keep[b]]), self.n_mem)])
                               for b in range(ids.size(0))])
        else:
            # as many vectors as <MEM> tokens appended (n_mem, or fewer: with the causal mask the first k of n_mem
            # vectors do not depend on the later <MEM> tokens, so appending k gives exactly the k-prefix; nested models)
            mem = h[ids == self.mem_id].view(ids.size(0), -1, h.size(-1))
        return self.connector(mem)

    def ratio_ks(self, lengths):
        """ratio models without frag: vectors per passage of the given token lengths."""
        assert not self.frag
        return [max(1, math.ceil(int(n) / self.ratio)) for n in lengths]

    def row_chunks(self, ids, ratio=None):
        """ratio models: chunk sizes for one passage's token ids (compress() pools these chunks; the Collator puts
        len(...) placeholders). Without frag: ceil(L / ratio) chunks as torch.tensor_split makes them. With frag: words
        of >= frag tokens get ceil(n / ratio) chunks of their own, the other tokens ratio at a time."""
        L, R = len(ids), (ratio or self.ratio)  # ratio: per-batch override (multi-ratio training, 2026-11-24)
        if not self.frag:
            k = max(1, math.ceil(L / R))  # R may be fractional (stage 3, continuous ratios): near-equal chunks
            q, r = divmod(L, k)
            return [q + 1] * r + [q] * (k - r)
        words, n = [], 0
        for i, t in enumerate(ids):
            if i and self._word_start[t]:
                words.append(n); n = 0
            n += 1
        words.append(n)
        out, cur = [], 0
        for n in words:
            if n >= self.frag:
                if cur:
                    out.append(cur); cur = 0
                k = -(-n // R)
                q, r = divmod(n, k)
                out += [q + 1] * r + [q] * (k - r)
                continue
            for _ in range(n):
                cur += 1
                if cur == R:
                    out.append(cur); cur = 0
        if cur:
            out.append(cur)
        return out

    def _enough(self, x, k=None):
        """Pool models: a passage shorter than n_mem tokens would leave empty chunks (mean = NaN; 58 of the first 89.6k
        PISCO-pool training passages are under 32 Llama tokens, which made the first pool runs diverge at k=32).
        Repeat each token so that every chunk gets at least one; passages with >= n_mem tokens are unchanged."""
        k = k or self.n_mem
        return x if x.size(0) >= k else x.repeat_interleave(-(-k // x.size(0)), dim=0)

    def _pool_k(self, dec_ids, comp_ids):
        """Pool models: the number of vectors per passage is the number of <MEM> placeholders the decoder input
        holds per compressed passage (the Collator decides it), so one model serves any k."""
        if self.pool and not self.ratio and comp_ids is not None:
            self.n_mem = int((dec_ids == self.mem_id).sum()) // comp_ids.size(0)

    def decoder_embeds(self, dec_ids, mem):
        """Decoder input embeddings with the <MEM> placeholders replaced by the compressed vectors."""
        emb = self.model.get_input_embeddings()(dec_ids)
        return emb.masked_scatter((dec_ids == self.mem_id).unsqueeze(-1), mem.to(emb.dtype))

    def forward(self, dec_ids, dec_mask, labels, comp_ids=None, comp_mask=None, weights=None,
                aux_ids=None, aux_mask=None, aux_labels=None, mem=None, rec_ids=None, rec_mask=None, rec_labels=None,
                nest_src=None, nest_k=None, comp_skip=None, dec_gate=None, ratio_k=None):
        """mem: precomputed compressed vectors (e.g. refined ones, scripts/refine_dump.py) used instead of the compressor.
        weights (training only): per-token loss weights aligned with labels -> weighted mean token loss.
        aux_* (training only, n_key_mem > 0): list the key numbers from the reserved vectors alone.
        rec_* (training only, qa with recon_weight > 0): rewrite the passage from the same vectors, + recon_weight x loss.
        Evaluation always uses the plain reconstruction loss, so val losses stay comparable across runs.
        nest_src, nest_k (nested training, Collator nested_ks): decoder row j reads the first nest_k[j] vectors of
        passage nest_src[j]; every passage is compressed once and appears once per k, so the token-mean loss is the
        mean over k of the prefix losses (Matryoshka)."""
        if ratio_k is not None:  # multi-ratio: this batch's compression ratio (the Collator chunked with it)
            self.ratio = _ratio_value(ratio_k)
        weighted = weights is not None and self.training
        if self.compress_ctx:
            self._pool_k(dec_ids, comp_ids)
            mem = self.compress(comp_ids, comp_mask, comp_skip) if mem is None else mem
            if nest_k is not None:
                mem = torch.cat([mem[s, :k] for s, k in zip(nest_src.tolist(), nest_k.tolist())])
            self._use("decoder")
            emb = self.decoder_embeds(dec_ids, mem)
            if dec_gate is not None:  # straight-through gates on kept-token embeddings (forward value 1)
                emb = emb * dec_gate.unsqueeze(-1).to(emb.dtype)
            inputs = dict(inputs_embeds=emb)
        else:
            self._use("decoder")
            inputs = dict(input_ids=dec_ids)
        nest_w = getattr(self, "nest_weights", None) if nest_k is not None and self.training else None
        out = self.model(**inputs, attention_mask=dec_mask, labels=None if weighted or nest_w else labels)
        if nest_w:  # weighted nested loss: sum over k of w_k x (token-mean loss of the rows reading the first k vectors)
            logits, tgt = out.logits[:, :-1].float(), labels[:, 1:]
            ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=-100,
                                 reduction="none").view(tgt.shape)
            valid = tgt != -100
            row_sum, row_n = (ce * valid).sum(1), valid.sum(1)
            loss = sum(w * row_sum[nest_k == k].sum() / row_n[nest_k == k].sum() for k, w in nest_w.items())
        elif weighted:
            logits, tgt, w = out.logits[:, :-1].float(), labels[:, 1:], weights[:, 1:]
            ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=-100, reduction="none")
            w = w.reshape(-1) * (tgt.reshape(-1) != -100)
            loss = (ce * w).sum() / w.sum()
        else:
            loss = out.loss
        if aux_ids is not None and self.training:
            aux = self.model(inputs_embeds=self.decoder_embeds(aux_ids, mem[:, -self.n_key_mem:]),
                             attention_mask=aux_mask, labels=aux_labels)
            loss = loss + self.key_aux_weight * aux.loss
        if rec_ids is not None and self.training:
            rec = self.model(inputs_embeds=self.decoder_embeds(rec_ids, mem), attention_mask=rec_mask, labels=rec_labels)
            loss = loss + self.recon_weight * rec.loss
        return {"loss": loss}

    @torch.no_grad()
    def generate(self, dec_ids, dec_mask, comp_ids=None, comp_mask=None, max_new_tokens=64, mem=None, comp_skip=None,
                 ratio_k=None):
        if ratio_k is not None:
            self.ratio = _ratio_value(ratio_k)
        # stop at the end of the assistant turn too: Qwen's config only stops at <|endoftext|>, which a decoder LoRA
        # trained on chat targets never learns to emit after <|im_end|> (it would run on into a new "user" turn)
        stop = list(dict.fromkeys(i for i in (self.tok.convert_tokens_to_ids("<|im_end|>"), self.tok.eos_token_id,
                                               self.model.config.eos_token_id) if isinstance(i, int) and i >= 0))
        kw = dict(attention_mask=dec_mask, max_new_tokens=max_new_tokens, do_sample=False,
                  pad_token_id=self.tok.pad_token_id, eos_token_id=stop)
        if self.compress_ctx:
            self._pool_k(dec_ids, comp_ids)
            mem = self.compress(comp_ids, comp_mask, comp_skip) if mem is None else mem
            self._use("decoder")
            out = self.model.generate(inputs_embeds=self.decoder_embeds(dec_ids, mem), **kw)
        else:
            self._use("decoder")
            out = self.model.generate(input_ids=dec_ids, **kw)[:, dec_ids.size(1):]
        return [s.strip() for s in self.tok.batch_decode(out, skip_special_tokens=True)]

    # ----- save / load -------------------------------------------------------------------------------
    def save(self, out_dir: str):
        os.makedirs(out_dir, exist_ok=True)
        self.model.save_pretrained(out_dir)  # one subfolder per adapter
        if self.cmodel is not None:  # dual: the compressor adapter lives on its own model
            self.cmodel.save_pretrained(out_dir)
        if self.compress_ctx:
            torch.save(self.connector.state_dict(), os.path.join(out_dir, "connector.pt"))
            if self.layer_mix:
                torch.save(self.mixer.state_dict(), os.path.join(out_dir, "mixer.pt"))
            if self.pool_pos:
                torch.save(self.pos_w.detach().cpu(), os.path.join(out_dir, "pool_pos.pt"))
            if self.pool_anchor:
                torch.save(self.anchor.state_dict(), os.path.join(out_dir, "pool_anchor.pt"))
            if self.router_on:
                torch.save({"q": self.r_q.state_dict(), "k": self.r_k.state_dict()}, os.path.join(out_dir, "router.pt"))
            if self.len_emb_max:
                torch.save(self.len_w.detach().cpu(), os.path.join(out_dir, "len_emb.pt"))
            if self.pool_attn:
                torch.save({"pos": self.pa_pos.detach().cpu(), "u": self.pa_u.detach().cpu()}, os.path.join(out_dir, "pool_attn.pt"))
        if getattr(self, "selector", None) is not None:
            torch.save(self.selector.state_dict(), os.path.join(out_dir, "selector.pt"))
        with open(os.path.join(out_dir, "compress_rag.json"), "w") as f:
            json.dump(self.cfg, f, indent=2)

    @classmethod
    def load(cls, ckpt_dir: str, **overrides):
        with open(os.path.join(ckpt_dir, "compress_rag.json")) as f:
            m = cls(**{**json.load(f), **overrides})
        for a in ADAPTERS:  # PEFT saves every non-"default" adapter in its own subfolder
            if a == "compressor" and not m.compress_ctx:
                continue
            set_peft_model_state_dict(m.cmodel if (a == "compressor" and m.cmodel is not None) else m.model,
                                      load_peft_weights(os.path.join(ckpt_dir, a)), adapter_name=a)
        if m.compress_ctx:
            m.connector.load_state_dict(torch.load(os.path.join(ckpt_dir, "connector.pt")))
            if m.layer_mix:
                m.mixer.load_state_dict(torch.load(os.path.join(ckpt_dir, "mixer.pt")))
            pp = os.path.join(ckpt_dir, "pool_pos.pt")
            if m.pool_pos and os.path.exists(pp):  # else keep the plain-mean start (mean-pool checkpoint + --pool_pos)
                m.pos_w.data.copy_(torch.load(pp))
            rt_ = os.path.join(ckpt_dir, "router.pt")
            if m.router_on and os.path.exists(rt_):
                d_ = torch.load(rt_); m.r_q.load_state_dict(d_["q"]); m.r_k.load_state_dict(d_["k"])
            pa_ = os.path.join(ckpt_dir, "pool_anchor.pt")
            if m.pool_anchor and os.path.exists(pa_):
                m.anchor.load_state_dict(torch.load(pa_))
            le = os.path.join(ckpt_dir, "len_emb.pt")
            if m.len_emb_max and os.path.exists(le):  # else zero start (stage 2 checkpoint + --len_emb)
                m.len_w.data.copy_(torch.load(le))
            pa = os.path.join(ckpt_dir, "pool_attn.pt")
            if m.pool_attn and os.path.exists(pa):  # else zero start (= mean pooling)
                d = torch.load(pa); m.pa_pos.data.copy_(d["pos"]); m.pa_u.data.copy_(d["u"])
            sp = os.path.join(ckpt_dir, "selector.pt")
            if os.path.exists(sp):
                m.add_selector()
                m.selector.load_state_dict(torch.load(sp))
        return m

    def add_selector(self):
        """HyCo2-style token keep classifier on the compressor's (layer-mixed) states: Linear(hidden, 1), fp32."""
        if getattr(self, "selector", None) is None:
            hidden = self.model.get_input_embeddings().weight.size(1)
            self.selector = torch.nn.Linear(hidden, 1).to(self.model.get_input_embeddings().weight.device)
        self.keep_h = True
