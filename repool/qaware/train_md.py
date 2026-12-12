"""Stage 2 (2026-12-01): multi-document QA with three architectures on one backbone (Llama-3.2-3B), same data, same
budget (B = 8 vectors x K passages = ratio 16 for 128-token passages), same decoder prompt, same loss weights.
  ours   : init bidir_mix_multi/final (bidirectional, mean pooling). Compressor reads the passage ALONE (precomputable).
           QueryReranker over the stored r2 vectors -> passage scores -> allocation -> exact merge to k_i vectors.
           Straight-through (x (1 + p - p.detach())) passes the QA gradient to the scores.
  oscar  : init recon/final (causal <MEM> compressor, n_mem 8 = PISCO-style stage 1). Compressor reads
           "Query: q\nDocument: d" + 8 <MEM> per passage, every passage gets 8 vectors.
  adamem : same init; "Query..Document" + 16 <MEM> + <RERANK>; linear head on <RERANK> = passage score; allocation;
           passage i keeps its first k_i <MEM> states.
Loss: generation CE on the uncompressed Llama-3.2-3B teacher answer (--answers; teacher = own backbone) + 0.1 x MSE(pool-standardised score,
pool-standardised MiniLM cross-encoder score) for ours / adamem. Allocation (ours / adamem): AdaMem rule, tau drawn from
{0.5, 1, 2} per question, k in [0, 16] (0 = passage dropped); the first --teacher_frac of steps allocate with the teacher
scores (stable start, same for both).
Eval (--eval): match accuracy per test file; ours also with uniform k and with teacher-score allocation; adamem also uniform.
usage: python product/qaware/train_md.py --arch ours --out ckpt/.../qaware_ours [--max_steps 400]
       python product/qaware/train_md.py --arch ours --eval ckpt/.../qaware_ours/final --tests nq20_gold0,hotpot"""
import argparse, json, math, os, random, sys, time
import torch
import torch.nn as nn
import torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arch import store_r2, merge_r2, allocate, QueryReranker


def store_rb(h, n, b):
    """12-05 two-stage store: keep the mean of every b consecutive token states (b = 2 / 4 / 8 -> 1/b of the storage); cnt = tokens covered.
    Query-time re-pooling (merge_r2) then merges stored vectors, so the finest resolution is ceil(n / b) vectors per passage."""
    if b == 2:
        return store_r2(h, n)
    m = (n + b - 1) // b
    v = torch.cat([h[:n], h.new_zeros(b * m - n, h.shape[1])], 0).view(m, b, -1).sum(1)
    cnt = torch.full((m,), float(b), device=h.device); cnt[-1] = float(n - (m - 1) * b)
    return v / cnt[:, None].to(h.dtype), cnt
from src.compress.data import messages, target_answer, SYSTEM, TEMPLATE_KW, _pad
from src.compress.model import CompressRAG, MEM
from src.metrics import match

LL = "ckpt/Llama-3.2-3B-Instruct_Llama-3.2-3B-Instruct"
INIT = {"ours": f"{LL}/bidir_mix_multi/final", "oscar": f"{LL}/mem16_mix_nested/final", "adamem": f"{LL}/mem16_mix_nested/final", "dast": f"{LL}/mem16_mix_nested/final", "qgc": f"{LL}/mem16_mix_nested/final"}
# 12-01 (fair start): OSCAR / AdaMem start from a <MEM> model pretrained exactly like ours (joint compressor + decoder,
# 600 steps wiki at 16 vectors per 128 tokens = r8, then 1200 steps mix data, nested k 2/4/8/16 = the MEM analogue of multi-ratio)
M_PER, M_MAX, DOC_TOK = 8, 16, int(os.environ.get("QA_DOC_TOK", 160))  # env QA_DOC_TOK: 256 for Qwen3-4B (text pre-cut at 160 Llama tokens, max 240 Qwen tokens, data/qaware/v2q)... 12-08 v2: passages cut at 160 tokens (= the <MEM> compressors' pretraining window; ours saw up to 512)
STORE = "r2"  # --store (default r2 so the queued eval of qgc_ours_set_shuf matches its training; new runs pass --store r1)
QA_RATIOS, REC_RATIOS = [], [2, 4, 8, 16, 32, 64]
RAW_TAU_EVAL = [0.0]  # 12-04 --raw_tau_eval: overrides the checkpoint's raw_tau (sharpness of a --raw allocator) at evaluation
JOINT_COMP = [False]  # 12-10
FUSE = ["", 1.0]
ALIGN_W = [0.0]  # 12-11 --align_w: see MD.mems (projected unit vectors pulled towards the scorer's own word embeddings of the text they cover)  # 12-11 --fuse_field / --fuse_w: z(allocator score) + w z(row[field]) at eval
ALLOC_Z = [False]  # 12-07 --alloc_zscore: allocate a --raw allocator's scores like external ones (z-score per question, --tau), not with its learned concentration
RAW_OVR = False  # --raw_override: reranker scores used as raw logits (no z-score), so the reranker's own confidence sets the sharpness
FREEZE_ENC = False  # --freeze_enc
QGC_TRAIN_N = [4, 8, 16, 32, 64]
LEN_BUDGET = False  # --len_budget (eval of a plain reader with the allocator runs' budget)
REINIT_EXTRA = False  # --reinit_extra  # 12-03 --qa_ratios / --recon_ratios
TAUS = [0.5, 1.0, 2.0]  # training temperatures (--taus)
RR_CFG = {"q": "comp", "dim": 1024, "layers": 4}  # set from --rr_q / --rr_dim / --rr_layers when training
RR_V1 = {"q": "emb", "dim": 512, "layers": 2}  # first version (checkpoints without qaware_extra.json)


def perm_ks(ks, caps, seed):
    """12-03: control for the allocation's SHAPE. Same multiset of k as the allocator gave, assigned to random
    passages (seeded per question); a k above a passage's cap is clipped and the excess goes to passages with room."""
    import random as _r
    ks = list(ks); _r.Random(seed).shuffle(ks); caps = list(caps)
    ex = 0
    for i in range(len(ks)):
        if ks[i] > caps[i]:
            ex += ks[i] - caps[i]; ks[i] = caps[i]
    for i in sorted(range(len(ks)), key=lambda i: caps[i] - ks[i], reverse=True):
        add = min(ex, caps[i] - ks[i]); ks[i] += add; ex -= add
    return ks


def hard_ks(sel, B, caps, ns):
    """Rerank-then-compress: the whole budget on the selected units (same pooling ratio for each, capped), 0 for the others."""
    S = set(int(i) for i in sel)
    return allocate(torch.zeros(len(ns)), B, 1.0, k_min=0, k_max=[c if i in S else 0 for i, c in enumerate(caps)], prior=[n if i in S else 1e-6 for i, n in enumerate(ns)])


def dast_scores(r, att="dast_a", alpha=0.5):
    """DAST Eq. 5 on precomputed signals (product/qaware/dast_scores.py): S_i = alpha * A_i - (1 - alpha) * P_i / sum P.
    att = "dast_a" (attention from the last prompt token, after the question) | "dast_actx" (from the end of the context); alpha 1 / 0 = one signal."""
    P = r["dast_p"]; sp = sum(P) or 1.0
    return [alpha * a_ - (1 - alpha) * p_ / sp for a_, p_ in zip(r[att], P)]


def sel_ks(sel, B, caps, ns):
    """Explicit allocations for diagnostics: list of indices = hard top-k; ("dbl", scores) = DAST doubling; ("gk", k, gold, r_rest) =
    every gold unit gets exactly k vectors (capped), every other unit a fixed ratio r_rest: the TOTAL is not fixed (12-04:
    how many vectors does the useful passage need, as a continuous curve?)."""
    if not isinstance(sel, tuple):
        return hard_ks(sel, B, caps, ns)
    if sel[0] == "ks":  # 12-04 explicit per-passage allocation from a file (no-query signals computed by unified_md.py), rescaled to this budget and caps
        w = [float(x) for x in sel[1]]; tw = sum(w) or 1.0; want = [B * x / tw for x in w]; k = [max(0, min(c, int(x))) for x, c in zip(want, caps)]
        while sum(k) < B:
            g = max((g for g in range(len(k)) if k[g] < caps[g]), key=lambda g: want[g] - k[g], default=None)
            if g is None:
                break
            k[g] += 1
        return k
    if sel[0] == "dbl":
        return dast_double(sel[1], B, caps, ns)
    _, k, gold, rr = sel
    return [min(c, k) if g else min(c, max(1, math.ceil(n / rr))) for c, n, g in zip(caps, ns, gold)]


def lambda_loss(s, L, margin=0.02, kind="ndcg2", cap=1.0):
    """12-04 (LambdaLoss, Wang et al. CIKM 2018) for the QA marginal-value signal. L [K] = QA loss when the budget is tilted to
    unit i (lower = more useful). Pairwise logistic loss on every pair whose loss gap exceeds `margin` nats, weighted by the gap
    (the 'gain difference', capped) times a rank discount from the CURRENT ranking: 'ndcg2' = |1/D(|ri-rj|) - 1/D(|ri-rj|+1)|
    (NDCG-Loss2), 'rank' = |1/D(ri) - 1/D(rj)| (LambdaRank), 'none' = 1. A question where no unit matters gives ~0 loss
    (the listwise softmax(-L / T) target instead turns 0.05-nat noise into a sharp target)."""
    s = s.float(); L = L.to(s.device).float(); K = s.shape[0]
    gap = (L[None, :] - L[:, None])  # gap[i, j] > 0: unit i is more useful than j
    w = gap.clamp(max=cap) * (gap > margin)
    rk = torch.empty(K, device=s.device); rk[s.detach().argsort(descending=True)] = torch.arange(1, K + 1, device=s.device).float()
    D = lambda x: torch.log2(1 + x)
    if kind == "ndcg2":
        d = (rk[:, None] - rk[None, :]).abs().clamp(min=1); w = w * (1 / D(d) - 1 / D(d + 1)).abs()
    elif kind == "rank":
        w = w * (1 / D(rk)[:, None] - 1 / D(rk)[None, :]).abs()
    return (w * F.softplus(-(s[:, None] - s[None, :]))).sum() / w.sum().clamp(min=1e-6) * w.sum().clamp(max=1.0)


def dast_double(scores, B, caps, ns):
    """DAST Alg. 1 as we read it (rate set not given in the paper; here 2r, r, r/2, r/4): every unit starts at half the uniform number of
    vectors, then the highest-scoring unit is doubled (up to 4x uniform) until the budget is used; leftovers go one by one down the ranking."""
    r = sum(ns) / max(1, B); k = [max(1, min(c, math.ceil(n / (2 * r)))) for n, c in zip(ns, caps)]; rem = B - sum(k)
    order = sorted(range(len(ns)), key=lambda i: -scores[i])
    for i in order:
        top = min(caps[i], math.ceil(ns[i] / (r / 4)))
        while rem > 0 and k[i] < top:
            add = min(k[i], top - k[i], rem); k[i] += add; rem -= add
    for i in order:
        if rem <= 0: break
        add = min(rem, caps[i] - k[i]); k[i] += add; rem -= add
    return k


def ans_span(md, r):
    """12-04 idea 7: token offsets (relative to the first target token) of the gold answer INSIDE the teacher sentence, or None if it does not occur.
    The QA loss over the whole teacher sentence prefers flat allocations (tau_table_targets); the answer tokens alone prefer what accuracy prefers."""
    t = r.get("target") or ""; ans = (r.get("answers") or [""])[0]; ix = t.lower().find(ans.lower()) if ans else -1
    if ix < 0:
        return None
    a0 = len(md.tok(t[:ix], add_special_tokens=False).input_ids); a1 = len(md.tok(t[:ix + len(ans)], add_special_tokens=False).input_ids)
    return (a0, max(a1, a0 + 1))


def zstd(x):
    return (x - x.mean()) / (x.std(unbiased=False) + 1e-6)


class MD:
    def __init__(self, arch, ckpt):
        self.arch = arch; self.m = m = CompressRAG.load(ckpt).cuda(); self.tok = m.tok
        if os.environ.get("DEC_CKPT"):  # 12-11 (8B reader, OOM guard): gradient checkpointing on the READER only (dual mode keeps the compressor separate)
            assert getattr(m, "dual", False) or os.environ["DEC_CKPT"] == "all", "DEC_CKPT is meant for dual (separate-reader) checkpoints"
            m.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); m.model.enable_input_require_grads()
        D = m.model.config.hidden_size
        self.rer_id = self.tok.convert_tokens_to_ids("<|reserved_special_token_1|>")  # Llama: an untrained reserved token
        if self.rer_id is None:  # 12-10: Qwen3 has no reserved_special_token_*; use the unused vision token <|quad_start|> (also untrained in text use)
            self.rer_id = self.tok.convert_tokens_to_ids("<|quad_start|>")
        assert self.rer_id is not None, "no rerank token for this tokenizer"
        self.kmax = M_MAX  # ours can go up to ceil(n/2) per passage (merge from r2); adamem is bounded by its 16 <MEM>
        self.extra = None
        cfgp = os.path.join(ckpt, "qaware_extra.json")
        self.rr = json.load(open(cfgp)) if os.path.exists(cfgp) else (dict(RR_CFG) if RR_CFG.get("train") else dict(RR_V1))  # old ckpts = v1
        if REINIT_EXTRA and RR_CFG.get("train"):  # 12-03: a NEW allocator (this run's --rr_* settings) on a trained reader
            self.rr = dict(RR_CFG)
        if arch == "ours" and self.rr["q"] == "set":  # 12-02: set-aware, reranker-free allocator on stored vectors
            from set_alloc import SetAllocator
            self.extra = SetAllocator(D, dim=self.rr["dim"], layers=self.rr["layers"], kmax=32).cuda(); self.extra.no_ce = True
            nn.init.normal_(self.extra.head.weight, std=0.02)
        elif arch == "ours" and self.rr["q"] == "minilm" and str(self.rr.get("init", "")).startswith("t5:"):
            # 12-09: monoT5 itself as the allocator reading the stored vectors, initialised from the teacher's weights (t5_alloc.py)
            from t5_alloc import T5Allocator
            self.extra = T5Allocator(D, self.rr["init"][3:], proj=self.rr.get("proj", "linear")).cuda(); self.btok = self.extra.tok
        elif arch == "ours" and self.rr["q"] == "minilm" and str(self.rr.get("init", "")).startswith("Qwen/"):
            # 12-04: the Qwen3 reranker architecture as the allocator, reading the stored vectors (qwen_alloc.py); everything else as for MiniLM
            from qwen_alloc import QwenAllocator, NAME
            from transformers import AutoTokenizer
            self.extra = QwenAllocator(D).cuda(); self.btok = AutoTokenizer.from_pretrained(NAME)
        elif arch == "ours" and self.rr["q"] == "minilm":  # 12-03: MiniLM-architecture allocator, question from text / decoder / compressor
            from minilm_alloc import MiniLMAllocator, TOK
            has = os.path.exists(os.path.join(ckpt, "qaware_extra.pt")) and not REINIT_EXTRA  # saved weights win over --rr_init
            self.extra = MiniLMAllocator(D, init="" if has else self.rr.get("init", ""), q_src=self.rr.get("q_src", "text"),
                                         n_layers_dec=m.model.config.num_hidden_layers + 1, share=bool(self.rr.get("share")), proj=self.rr.get("proj", "linear")).cuda()
            self.extra.independent = bool(self.rr.get("indep"))  # ablation: every unit sees only itself + the question (cross-encoder style)
            if self.rr.get("raw") and not has:
                nn.init.zeros_(self.extra.head.weight)  # raw scores: every unit starts with the same score = uniform allocation
            if self.rr.get("q_src", "text") == "text":
                from transformers import AutoTokenizer
                self.btok = AutoTokenizer.from_pretrained(TOK)
        elif arch == "ours":
            self.extra = QueryReranker(D, dim=self.rr["dim"], layers=self.rr["layers"]).cuda()
        elif arch == "adamem" or (arch == "oscar" and self.rr.get("oscar_rr")):
            # 12-04: OSCAR must train its reranking score too (--oscar_rr): <RERANK> token after the <MEM> tokens, linear head,
            # distilled from the MiniLM reranker (row["ce"]) like AdaMem; at test time the passages can be reranked and only the top N kept
            self.extra = nn.Linear(D, 1).cuda()
        p = os.path.join(ckpt, "qaware_extra.pt")
        if self.rr["q"] == "none":
            self.extra = None
        if RR_CFG.get("train") and RR_CFG.get("tau_scales"):  # 12-04 --tau_scales: add a per-question concentration head to a trained allocator
            self.rr["tau_scales"] = RR_CFG["tau_scales"]
        if self.rr.get("tau_scales") and hasattr(self.extra, "add_tau_head"):
            self.extra.add_tau_head(len(self.rr["tau_scales"]))
        if self.extra is not None and os.path.exists(p) and not REINIT_EXTRA:  # --reinit_extra: fresh allocator on a trained reader
            miss = self.extra.load_state_dict(torch.load(p), strict=not self.rr.get("tau_scales"))
            if self.rr.get("tau_scales"):
                print("allocator loaded; missing keys (new tau head expected only):", list(miss.missing_keys), flush=True)

    def msgs(self, r, bg):
        """Prompt layout. rr["q_first"]: "" = Background then Question (old); "first" = Question then Background (the allocator
        can read the question from the decoder's prefill); "both" = Question, Background, Question again."""
        qf = self.rr.get("q_first", "")
        if not qf:
            return messages("qa", r, bg)
        u = f"Question: {r['question']}\n\nBackground:\n{bg}" + (f"\n\nQuestion: {r['question']}" if qf == "both" else "")
        return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": u}, {"role": "assistant", "content": target_answer(r)}]

    @torch.no_grad()
    def q_dec(self, row):
        """Decoder states of the prompt prefix up to the first compressed vector (system + "Question: ...\n\nBackground:\n"),
        every layer, question span only -> [1, L, Tq, D]. Causal decoder: these are exactly the states of the real prompt's
        prefix, so inference reuses the prefill (KV cache); detached, the allocator loss does not reach the decoder."""
        m = self.m; assert self.rr.get("q_first"), "q_src dec needs the question before the vectors (--q_first first|both)"
        p = self.tok.apply_chat_template(self.msgs(dict(row, target=""), MEM)[:-1], add_generation_prompt=True, **TEMPLATE_KW)
        p = p[:p.index(m.mem_id)]; nq = len(self.ids(f"Question: {row['question']}\n\nBackground:\n", 96))
        was = m.model.training; m.model.eval(); m._use("decoder")
        x = torch.tensor([p], device="cuda")
        hs = m.model(input_ids=x, attention_mask=torch.ones_like(x), output_hidden_states=True).hidden_states
        m.model.train(was)
        return torch.stack([h[0, -nq:] for h in hs]).float()[None]

    def ids(self, t, n=DOC_TOK):
        return self.tok(t, add_special_tokens=False).input_ids[:n]

    def mems(self, row, mode, tau=1.0, scores_override=None, noise=None, sel=None):
        """Compress one question's pool -> (flat vectors [sum k, D], ks, predicted scores or None)."""
        m, K = self.m, len(row["docs"]); B = M_PER * K
        if self.arch == "ours":
            ctx = [self.ids(d) for d in row["docs"]]
            ids = _pad(ctx, self.tok.pad_token_id, "left").cuda(); mask = _pad([[1] * len(c) for c in ctx], 0, "left").cuda()
            ec = int(os.environ.get("ENC_CKPT", 0))  # 12-11 (ICL rows with ~56 units, OOM guard): encode ENC_CKPT passages at a time under gradient checkpointing (same gradients, less memory)
            if ec and torch.is_grad_enabled() and K > ec:
                from torch.utils.checkpoint import checkpoint as _ck
                h = torch.cat([_ck(m.encode, ids[i:i + ec], mask[i:i + ec], use_reentrant=False) for i in range(0, K, ec)])
            else:
                h = m.encode(ids, mask)
            # stored representation: r1 = every token state (any boundary, cap n), r2 = pair means (cap ceil(n/2)); 12-03 default r1
            st = [((h[i][mask[i].bool()], torch.ones(len(ctx[i]), device=h.device)) if STORE == "r1" else store_rb(h[i][mask[i].bool()], len(ctx[i]), int(STORE[1:])))
                  for i in range(K)]
            Mx = max(s[0].shape[0] for s in st); D = h.shape[-1]
            v2 = torch.zeros(K, Mx, D, device=h.device, dtype=h.dtype); pm = torch.zeros(K, Mx, dtype=torch.bool, device=h.device)
            for i, (v, _) in enumerate(st):
                v2[i, :v.shape[0]] = v; pm[i, :v.shape[0]] = True
            if self.rr["q"] == "none":  # 12-01 ours_ce: no learned reranker; allocation = the RAG pipeline's MiniLM scores
                sc = torch.tensor(scores_override if scores_override is not None else row.get("ce", [0.0] * K), device=h.device)  # round-2 scores (eval_multiround)
                if mode == "ratio":  # 12-03: one ratio for the whole example, pooled from the FULL token states with the
                    # model's own chunks (row_chunks = ceil(n / r) near-equal chunks, as in stage 1 / page 3); no r2 store
                    self.last = (ctx, [x[0] for x in st] if STORE == "r1" else [h[i][mask[i].bool()] for i in range(K)])
                    out, lens, real = [], [], []
                    for c, x in zip(ctx, self.last[1]):
                        v, ln = self.pool_native(x, c, self.cur_ratio); out.append(v); lens += ln; real.append(len(ln))
                    return m.connector(m._add_len(torch.cat(out, 0), lens)), real, None
                else:
                    caps0 = [min(self.kmax, x[0].shape[0]) for x in st]; ns0 = [len(c) for c in ctx]; pr0 = None
                    if LEN_BUDGET:  # 12-03 --len_budget: same budget and length prior as the allocator runs (overall ratio 128 / M_PER)
                        B = max(1, math.ceil(sum(ns0) * M_PER / 128)); pr0 = ns0
                    ks = (allocate(torch.zeros(K), B, 1.0, k_min=0, k_max=caps0, prior=pr0) if LEN_BUDGET else [M_PER] * K) if mode == "uniform" else allocate(sc.float(), B, tau, k_min=0, k_max=caps0, prior=pr0, zscore=not RAW_OVR)
                    if sel is not None:
                        ks = sel_ks(sel, B, caps0, ns0)
                    if mode == "perm":
                        ks = perm_ks(ks, [min(self.kmax, x[0].shape[0]) for x in st], __import__("zlib").crc32(row["question"].encode()))
                self.last = (ctx, st)
                out, lens, real = [], [], []
                for i, k in enumerate(ks):
                    if k == 0:
                        real.append(0); continue
                    v, ln = merge_r2(st[i][0], st[i][1], k); real.append(v.shape[0]); out.append(v); lens += [int(x) for x in ln.round().tolist()]
                return m.connector(m._add_len(torch.cat(out, 0), lens)), real, None
            qi = torch.tensor([self.ids(row["question"], 64) or self.ids("?")], device=h.device, dtype=torch.long)
            if self.rr["q"] in ("set", "minilm"):  # passages: their r2 store merged to 4 vectors (stage-2 input); question: one compressor pass
                fs = []
                for v2i, c2i in st:
                    v4, _ = merge_r2(v2i, c2i, min(4, v2i.shape[0])); fs.append(torch.cat([v4, v4[-1:].expand(4 - v4.shape[0], -1)], 0))
                f = torch.stack(fs).float().detach()[None]; flen = None
                if self.rr["q"] == "minilm" and self.rr.get("feat", "pool4") == "tok":  # 12-03: the allocator reads the stored
                    f = v2.float().detach()[None]; flen = pm.sum(1)  # TOKEN states, nothing is pooled before the allocation
                elif self.rr["q"] == "minilm" and self.rr.get("feat", "pool4") in ("r16", "r8", "r4"):
                    fr = int(self.rr["feat"][1:])  # the allocator's view of a unit: its token states pooled at ratio fr (r4 = finer, 4x more vectors than r16)
                    # 12-03: the allocator may read a COARSE view (every unit at ratio 16: ceil(n / 16) chunk means of its
                    # token states); only the vectors given to the decoder must be pooled after the allocation, from the token states
                    with torch.set_grad_enabled(JOINT_COMP[0] and torch.is_grad_enabled()):  # 12-10 --joint_comp: the rank loss reaches the compressor
                        pv = [self.pool_native(h[i][mask[i].bool()].float(), ctx[i], fr)[0] for i in range(K)]
                    flen = torch.tensor([x.shape[0] for x in pv], device=h.device); f = torch.zeros(1, K, int(flen.max()), h.shape[-1], device=h.device)
                    for i, x in enumerate(pv):
                        f[0, i, :x.shape[0]] = x
                    self._align = None
                    if ALIGN_W[0] > 0 and torch.is_grad_enabled() and hasattr(self.extra, "bert"):
                        # 12-11 last vector-scorer try (is it the projector in front of the reranker?): the pretrained scorer matches
                        # WORDS; a freshly projected LLM state is not a word to it. Auxiliary loss: u_inp(view vector) -> mean of the
                        # scorer's own word embeddings of the wordpieces of the text span that vector covers (1 - cos + MSE).
                        txt, src = [], []
                        for i in range(K):
                            o = 0
                            for j, sz in enumerate(self.m.row_chunks(ctx[i], fr)):
                                txt.append(self.tok.decode(ctx[i][o:o + sz])); src.append(f[0, i, j]); o += sz
                        bi = self.btok(txt, add_special_tokens=False, padding=True, return_tensors="pt").to(h.device)
                        wm = bi.attention_mask[..., None].float(); ok = wm.sum((1, 2)) > 0
                        tg = ((self.extra.bert.embeddings.word_embeddings(bi.input_ids).float() * wm).sum(1) / wm.sum(1).clamp(min=1)).detach()[ok]
                        pr = self.extra.u_inp(torch.stack(src)[ok]).float()
                        self._align = (1 - F.cosine_similarity(pr, tg, -1)).mean() + F.mse_loss(pr, tg)
                qs = self.rr.get("q_src", "text") if self.rr["q"] == "minilm" else "set"
                if qs == "text":  # MiniLM's own tokenizer + word embeddings
                    q = self.btok(row["question"], truncation=True, max_length=64, return_tensors="pt", add_special_tokens=not str(self.rr.get("init", "")).startswith(("Qwen/", "t5:"))).input_ids.to(h.device)
                elif qs == "dec":  # the reader decoder's own states of the question (prefill, zero extra cost)
                    q = self.q_dec(row)
                else:
                    q = m.encode(qi, torch.ones_like(qi))[0].float().detach()
                    q = q.mean(0)[None] if qs == "set" else q[None]
                s = (self.extra(f, q, None, flen) if flen is not None else self.extra(f, q, torch.zeros(1, K, device=h.device)))[0]
                alloc_s = torch.tensor(scores_override, device=s.device) if scores_override is not None else s.detach()
                if FUSE[0] and scores_override is None:  # 12-11 (what does the vector scorer miss?): late fusion with a lexical score
                    alloc_s = zstd(alloc_s.float()) + FUSE[1] * zstd(torch.tensor([float(x) for x in row[FUSE[0]]], device=s.device))
                raw = bool(self.rr.get("raw")) and scores_override is None and not ALLOC_Z[0]  # raw scores (zero-init head = uniform at start), own temperature
                if raw:
                    tau = RAW_TAU_EVAL[0] or self.rr.get("raw_tau", 1.0)
                    if self.rr.get("tau_scales") and getattr(self.extra, "tau_logits", None) is not None:
                        # per-question temperature: geometric mean of the multipliers under the head's distribution (zero-init head = geometric mean of the grid)
                        self.tau_lg = self.extra.tau_logits[0].float()
                        tau = tau * float(torch.exp((F.softmax(self.tau_lg.detach(), 0) * torch.log(torch.tensor(self.rr["tau_scales"], device=s.device))).sum()))
                if noise is not None:  # 12-03 perturbation training: the allocation is made from (z-scored) scores + noise
                    alloc_s = (s.detach().float() if raw else zstd(s.detach().float())) + noise.to(s.device)
                caps = [min(self.kmax, x[0].shape[0]) for x in st]; ns = [len(c) for c in ctx]
                self._mv = (st, caps, ns)  # kept for mv_losses (marginal value of each unit)
                lp = self.rr.get("len_prior")  # length-aware: budget = overall ratio 128 / M_PER, share ~ length x softmax(score)
                Bq = max(1, math.ceil(sum(ns) * M_PER / 128)) if lp else B; pri = ns if lp else None
                if sel is not None:  # 12-03 hard rerank-then-compress: only the selected units, same ratio for each, the others get 0
                    ks = sel_ks(sel, Bq, caps, ns)
                elif mode == "uniform":
                    ks = allocate(torch.zeros(K), Bq, 1.0, k_min=0, k_max=caps, prior=pri) if lp else [M_PER] * K
                else:
                    ks = allocate(alloc_s.float(), Bq, tau, k_min=0, k_max=caps, prior=pri, zscore=not raw)
                if mode == "perm":
                    ks = perm_ks(ks, caps, __import__("zlib").crc32(row["question"].encode()))
                p = F.softmax(s / tau, 0); out, lens, real = [], [], []
                for i, k in enumerate(ks):
                    if k == 0:
                        real.append(0); continue
                    v, ln = merge_r2(st[i][0], st[i][1], k); real.append(v.shape[0])
                    g = 1 + p[i] - p[i].detach()  # straight-through: the QA loss also reaches the allocator
                    out.append(((v.float() * g).to(v.dtype)) if not self.rr.get("no_st") else v); lens += [int(x) for x in ln.round().tolist()]
                return m.connector(m._add_len(torch.cat(out, 0), lens)), real, s
            if self.rr["q"] == "comp":  # 12-01 v2: question through the compressor, same space as the passage states
                q = m.encode(qi, torch.ones_like(qi))
            else:  # v1: raw token embeddings (no context, layer 0 vs last-layer passage states -> rank loss stuck at ~1.6)
                q = m.model.get_input_embeddings()(qi)
            s, _ = self.extra(q.float(), v2.float(), pm)
            alloc_s = torch.tensor(scores_override, device=s.device) if scores_override is not None else s.detach()
            ks = [M_PER] * K if mode == "uniform" else allocate(alloc_s.float(), B, tau, k_min=0, k_max=([min(self.kmax, x[0].shape[0]) for x in st] if self.arch == 'ours' else self.kmax))
            p = F.softmax(zstd(s) / tau, 0)
            out, lens, real = [], [], []
            for i, k in enumerate(ks):
                if k == 0:
                    real.append(0); continue
                v, ln = merge_r2(st[i][0], st[i][1], k); real.append(v.shape[0])  # short passages: k capped at ceil(n/2)
                g = 1 + p[i] - p[i].detach()  # straight-through: forward x1
                out.append((v.float() * g).to(v.dtype)); lens += [int(x) for x in ln.round().tolist()]
            mem = m.connector(m._add_len(torch.cat(out, 0), lens))
            return mem, real, s
        # oscar / adamem: query-conditioned <MEM> compressor
        if self.arch == "qgc":
            return self._qgc(row, mode)
        if self.arch == "dast":
            # 12-04 DAST-style baseline. Beacon-like QUERY-AGNOSTIC compressor: the LLM reads the passage alone followed by
            # M_MAX <MEM> tokens, the first k are kept (nested). Training: random non-uniform allocations (the paper does not say the dynamic
            # allocation is used in training), 30 % uniform. Inference: the DAST rule (perplexity + attention, dast_scores.py) via scores_override.
            ctx = [self.ids("Document: ", 8) + self.ids(d) + [m.mem_id] * M_MAX for d in row["docs"]]
            ids = _pad(ctx, self.tok.pad_token_id, "left").cuda(); mask = _pad([[1] * len(c) for c in ctx], 0, "left").cuda()
            h = m.encode(ids, mask); T_ = h.shape[1]
            if LEN_BUDGET and not m.training:
                # 12-08 v2: budget-matched eval, as for AdaMem: the same total as ours (overall ratio 128 / M_PER of the real token count), length prior
                ns_ = [len(self.ids(d)) for d in row["docs"]]; Bq = max(1, math.ceil(sum(ns_) * M_PER / 128)); caps_ = [min(M_MAX, n) for n in ns_]
                sc = torch.zeros(K) if (mode == "uniform" or scores_override is None) else torch.tensor(scores_override).float()
                ks = allocate(sc, Bq, 1.0 if mode == "uniform" else tau, k_min=0, k_max=caps_, prior=ns_)
            elif mode == "uniform" or (scores_override is None and random.random() < 0.3):
                ks = [M_PER] * K
            else:
                sc = torch.tensor(scores_override).float() if scores_override is not None else torch.randn(K)
                ks = allocate(sc, B, tau, k_min=0, k_max=self.kmax)
            return m.connector(torch.cat([h[i, T_ - M_MAX: T_ - M_MAX + k] for i, k in enumerate(ks) if k > 0], 0)), ks, None
        n_app = M_PER if self.arch == "oscar" else M_MAX
        pre = self.ids(f"Query: {row['question']}\nDocument: ", 64)
        orr = self.arch == "oscar" and self.extra is not None
        ctx = [pre + self.ids(d) + [m.mem_id] * n_app + ([self.rer_id] if self.arch == "adamem" or orr else []) for d in row["docs"]]
        ids = _pad(ctx, self.tok.pad_token_id, "left").cuda(); mask = _pad([[1] * len(c) for c in ctx], 0, "left").cuda()
        h = m.encode(ids, mask)
        if self.arch == "oscar":
            if not orr:
                return m.connector(h[:, -M_PER:].reshape(-1, h.shape[-1])), [M_PER] * K, None
            s = self.extra(h[:, -1].float()).squeeze(-1)
            keep = list(range(K)) if (mode == "uniform" or sel is None or isinstance(sel, tuple)) else sorted(sel)  # hard rerank: top-N passages, M_PER vectors each
            return m.connector(h[keep, -M_PER - 1:-1].reshape(-1, h.shape[-1])), [M_PER if i in keep else 0 for i in range(K)], s
        s = self.extra(h[:, -1].float()).squeeze(-1)
        alloc_s = torch.tensor(scores_override, device=s.device) if scores_override is not None else s.detach()
        if LEN_BUDGET and self.arch == "adamem" and not m.training:
            # 12-07 (why does AdaMem get more vectors than us?) budget-matched eval: the SAME total as ours (overall ratio 128 / M_PER of
            # the pool's real token count) and the same length prior (uniform = length-proportional); AdaMem's own scores still decide the
            # shares. Default off = AdaMem's native M_PER per passage (160 / 80 / 80 vs ours 158 / 80 / 65).
            ns_ = [len(self.ids(d)) for d in row["docs"]]; Bq = max(1, math.ceil(sum(ns_) * M_PER / 128)); caps_ = [min(self.kmax, n) for n in ns_]
            ks = allocate(torch.zeros(K) if mode == "uniform" else alloc_s.float().cpu(), Bq, 1.0 if mode == "uniform" else tau, k_min=0, k_max=caps_, prior=ns_)
        else:
            ks = [M_PER] * K if mode == "uniform" else allocate(alloc_s.float(), B, tau, k_min=0, k_max=([min(self.kmax, x[0].shape[0]) for x in st] if self.arch == 'ours' else self.kmax))
        mem = torch.cat([h[i, -M_MAX - 1:-M_MAX - 1 + k] for i, k in enumerate(ks) if k > 0], 0)
        return m.connector(mem), ks, s

    def _layers(self, a, b, **kw):
        """Backbone layers [a:b] with the compressor adapter (QGC: 2 encoder + 2 reviewing layers initialised from the LLM)."""
        m = self.m; m._use("compressor"); core = m.model.get_base_model().model; full = core.layers
        flagged = [x for x in m.model.modules() if getattr(x, "gradient_checkpointing", False)]
        for x in flagged:
            x.gradient_checkpointing = False
        core.layers = full[a:b]
        try:
            return m.model(**kw, output_hidden_states=True).hidden_states[-1]
        finally:
            core.layers = full
            for x in flagged:
                x.gradient_checkpointing = True

    def _qgc(self, row, mode):
        """12-04 QGC-style baseline (Cao et al., ACL 2024). Per passage: 2 layers over [query ; passage] (jointly, causal),
        query-guided pooling inside contiguous n-grams (w_i = softmax over the n-gram of mean(h_query) . h_i / sqrt(D)), 2 reviewing layers over
        [h_query ; h_passage ; pooled] (the pooled positions are kept), alignment = our connector. n-gram size: training = one n per example from
        {4, 6, 8, 10, 16}; "uniform" = 128 / M_PER for every passage; otherwise their dynamic rule n_k = min(2 rank_k, 16) with the reranker = row["ce"]
        (MiniLM), dropping the lowest-ranked passages until the total fits the budget M_PER x K (their score threshold).
        Deviations: LoRA on the 4 layers instead of full fine-tuning, the decoder is trained like every other baseline here, CE on the teacher target only."""
        m, K = self.m, len(row["docs"]); B = M_PER * K; D = m.model.config.hidden_size
        q = self.ids(f"Query: {row['question']}\nDocument: ", 64); Lq = len(q); docs = [self.ids(d) for d in row["docs"]]
        if LEN_BUDGET and not m.training:  # 12-08 v2: the same total as ours (overall ratio 128 / M_PER of the real token count)
            B = max(1, math.ceil(sum(len(d) for d in docs) * M_PER / 128))
        if mode == "uniform":
            ns = [max(1, 128 // M_PER)] * K
        elif m.training:
            ns = [random.choice(QGC_TRAIN_N)] * K  # v1 {4,6,8,10,16}; v2 = the ratio range of every other method (4..64)
        else:
            order = sorted(range(K), key=lambda j: -row["ce"][j]); ns = [0] * K; tot = 0
            for rank, j in enumerate(order, 1):
                n = min(2 * rank, 16); k = math.ceil(len(docs[j]) / n)
                if tot + k > B:
                    if tot == 0:  # 12-09: even the top passage at its rank's n exceeds the budget (short HQA budgets) -> keep it, coarsened to fit
                        n = math.ceil(len(docs[j]) / B); ns[j] = n; tot = math.ceil(len(docs[j]) / n)
                    break
                ns[j] = n; tot += k
        keep = [j for j in range(K) if ns[j] > 0]; ctx = [q + docs[j] for j in keep]
        ids = _pad(ctx, self.tok.pad_token_id, "left").cuda(); mask = _pad([[1] * len(c) for c in ctx], 0, "left").cuda()
        h = self._layers(0, 2, input_ids=ids, attention_mask=mask); T_ = h.shape[1]; seqs, ks = [], [0] * K
        for i, j in enumerate(keep):
            nd = len(docs[j]); hd = h[i, T_ - nd:]; hq = h[i, T_ - nd - Lq: T_ - nd]; n = ns[j]; G = math.ceil(nd / n)
            gid = torch.arange(nd, device=hd.device) // n; sc = (hd.float() @ hq.float().mean(0)) / math.sqrt(D)
            w = torch.exp(sc - sc.max()); den = torch.zeros(G, device=hd.device).index_add_(0, gid, w)
            pooled = torch.zeros(G, D, device=hd.device, dtype=hd.dtype).index_add_(0, gid, (w / den[gid])[:, None].to(hd.dtype) * hd)
            seqs.append(torch.cat([hq, hd, pooled], 0)); ks[j] = G
        L = max(x.shape[0] for x in seqs)
        E = torch.stack([torch.cat([x.new_zeros(L - x.shape[0], D), x], 0) for x in seqs]); am = torch.tensor([[0] * (L - x.shape[0]) + [1] * x.shape[0] for x in seqs], device=E.device)
        rv = self._layers(2, 4, inputs_embeds=E, attention_mask=am)
        mem = torch.cat([rv[i, L - ks[j]:] for i, j in enumerate(keep)], 0)
        return m.connector(mem), ks, None

    def qgc_recon(self, row, mem, ks, rng, n_p=4):
        """12-05: reconstruction loss for --arch qgc. The <MEM>-token baselines start from a compressor pretrained with reconstruction (mem64_mix); the QGC
        path (2 + 2 early layers, pooling, connector) had no pretraining and after 800 QA steps its reader still ignored the passages (same accuracy with the
        passages of another question). Here the decoder must repeat up to n_p passages of the question from their own QGC vectors (already computed for the
        QA forward, so no extra compressor pass)."""
        m = self.m; idx = [j for j, k in enumerate(ks) if k > 0]; sel = sorted(rng.sample(idx, min(n_p, len(idx)))); off = [0]
        for k in ks:
            off.append(off[-1] + k)
        seqs, labels, vs = [], [], []
        for j in sel:
            msgs = messages("recon", {"context": self.tok.decode(self.ids(row["docs"][j]))}, MEM * ks[j])
            prompt = self.tok.apply_chat_template(msgs[:-1], add_generation_prompt=True, **TEMPLATE_KW); full = self.tok.apply_chat_template(msgs, **TEMPLATE_KW)
            seqs.append(full); labels.append([-100] * len(prompt) + full[len(prompt):]); vs.append(mem[off[j]: off[j + 1]])
        ids = _pad(seqs, self.tok.pad_token_id, "right").cuda(); mask = _pad([[1] * len(x) for x in seqs], 0, "right").cuda(); lab = _pad(labels, -100, "right").cuda()
        m._use("decoder")
        return m.model(inputs_embeds=m.decoder_embeds(ids, torch.cat(vs, 0)), attention_mask=mask, labels=lab).loss

    def dec_batch(self, rows, kss, gen):
        seqs, labels = [], []
        for r, ks in zip(rows, kss):
            bg = "\n".join(MEM * k for k in ks if k > 0)
            msgs = self.msgs(dict(r, target=r.get("target") or "") if gen else r, bg)  # test rows have no target
            prompt = self.tok.apply_chat_template(msgs[:-1], add_generation_prompt=True, **TEMPLATE_KW)
            if gen:
                seqs.append(prompt); continue
            full = self.tok.apply_chat_template(msgs, **TEMPLATE_KW)
            seqs.append(full); labels.append([-100] * len(prompt) + full[len(prompt):])
        side = "left" if gen else "right"
        out = {"dec_ids": _pad(seqs, self.tok.pad_token_id, side).cuda(), "dec_mask": _pad([[1] * len(s) for s in seqs], 0, side).cuda()}
        if not gen:
            out["labels"] = _pad(labels, -100, side).cuda()
        return out

    @torch.no_grad()
    def mv_losses(self, row, tau_b, chunk=5, cands=None, zscore=True, span=None):
        """12-03 marginal-value signal (QA loss only, no gold): for every unit i, the QA loss when the SAME budget is tilted
        towards unit i (allocate(one-hot_i, tau_b): unit i gets ~e^(sqrt(K)/tau_b) x the share of the others). One batched
        no-grad decoder pass over the K variants. Returns losses [K] (lower = giving unit i resolution helps the answer)."""
        m = self.m; st, caps, ns = self._mv; K = len(ns); lp = self.rr.get("len_prior")
        Bq = max(1, math.ceil(sum(ns) * M_PER / 128)) if lp else M_PER * K; out = []
        # cands (best-of-N): a list of whole score vectors instead of the K one-hot tilts; each is allocated at temperature tau_b
        cands = [F.one_hot(torch.tensor(i), K).float() for i in range(K)] if cands is None else cands
        for a0 in range(0, len(cands), chunk):
            mems, kss = [], []
            for i in range(a0, min(len(cands), a0 + chunk)):
                ks = allocate(cands[i].float().cpu(), Bq, tau_b, k_min=0, k_max=caps, prior=ns if lp else None, zscore=zscore); vs, lens, real = [], [], []
                for j, k in enumerate(ks):
                    if k == 0:
                        real.append(0); continue
                    v, ln = merge_r2(st[j][0], st[j][1], k); real.append(v.shape[0]); vs.append(v); lens += [int(x) for x in ln.round().tolist()]
                mems.append(m.connector(m._add_len(torch.cat(vs, 0), lens))); kss.append(real)
            d = self.dec_batch([row] * len(kss), kss, gen=False); m._use("decoder")
            lg = m.model(inputs_embeds=m.decoder_embeds(d["dec_ids"], torch.cat(mems, 0)), attention_mask=d["dec_mask"]).logits
            lab = d["labels"][:, 1:]; msk = lab != -100
            if span is not None:  # 12-04: CE only on the tokens of the gold answer INSIDE the target sentence (token offsets relative to the first target token)
                first = int(msk[0].float().argmax()); keep = torch.zeros_like(msk); keep[:, first + span[0]: first + span[1]] = True; msk = msk & keep
            rowi = msk.nonzero()[:, 0]  # CE only at the answer positions (full-vocab logits are large)
            ce = F.cross_entropy(lg[:, :-1][msk].float(), lab[msk], reduction="none"); del lg
            out.append(torch.zeros(len(kss), device=ce.device).index_add_(0, rowi, ce) / msk.sum(1).clamp(min=1))
        return torch.cat(out)

    def pool_native(self, x, ids, ratio):
        """x [n, D] token states of one passage -> (chunk means [k, D], chunk lengths), chunks = m.row_chunks(ids, ratio)."""
        sizes = self.m.row_chunks(ids, ratio)
        return torch.stack([c.mean(0) for c in torch.split(x, sizes)]), sizes

    def recon_loss(self, ratio, rng):
        """12-03: reconstruction aux on ONE random passage of the last pool, at its own random ratio (full states, native chunks)."""
        ctx, hs = self.last; j = rng.randrange(len(ctx)); m = self.m
        v, ln = self.pool_native(hs[j], ctx[j], ratio); k = len(ln)
        mem = m.connector(m._add_len(v, ln))
        if not hasattr(self, "ct"):
            from src.compress.data import Collator
            self.ct = Collator(m, "recon", fixed_ratio=8)
        d = {kk: vv.cuda() for kk, vv in self.ct._decode([{"context": self.tok.decode(ctx[j])}], {}, [MEM * k]).items()}
        m._use("decoder")
        return m.model(inputs_embeds=m.decoder_embeds(d["dec_ids"], mem), attention_mask=d["dec_mask"], labels=d["labels"]).loss

    def params(self, freeze_reader=False):
        if freeze_reader:  # 12-03: only the allocator learns (reader = compressor + connector + decoder frozen)
            for q in self.m.parameters():
                q.requires_grad_(False)
            return [], (list(self.extra.parameters()) if self.extra is not None else [])
        self.m.set_trainable(compressor=not FREEZE_ENC, decoder=True)  # --freeze_enc: the stored vectors stay valid, only the decoder (+ allocator) learns
        ps = [p for p in self.m.parameters() if p.requires_grad]
        return ps, (list(self.extra.parameters()) if self.extra is not None else [])

    def save(self, out):
        self.m.save(out)
        json.dump(self.rr, open(os.path.join(out, "qaware_extra.json"), "w"))  # also for rr_q none (ours_ce)
        if self.extra is not None:
            torch.save(self.extra.state_dict(), os.path.join(out, "qaware_extra.pt"))
            json.dump(self.rr, open(os.path.join(out, "qaware_extra.json"), "w"))


def train(a):
    global TAUS, M_MAX, STORE, QA_RATIOS, REC_RATIOS, REINIT_EXTRA, M_PER, FREEZE_ENC
    FREEZE_ENC = a.freeze_enc
    MPERS = [int(x) for x in a.m_pers.split(",") if x]
    REINIT_EXTRA = a.reinit_extra
    STORE = a.store
    QA_RATIOS = [int(x) for x in a.qa_ratios.split(",") if x]; REC_RATIOS = [int(x) for x in a.recon_ratios.split(",") if x]
    assert not (a.recon_w > 0 and (a.bs != 1 or not QA_RATIOS)), "recon aux assumes bs 1 and --qa_ratios (native pooling)"
    M_MAX = a.m_max  # adamem: <MEM> appended per passage (= per-passage cap); 64 with the n_mem-64 pretraining
    TAUS = [float(x) for x in a.taus.split(",")]
    JOINT_COMP[0] = a.joint_comp
    RR_CFG.update(proj=a.rr_proj); ALIGN_W[0] = a.align_w  # 12-11: allocator input projector (linear | mlp)
    RR_CFG.update(oscar_rr=bool(a.oscar_rr), tau_scales=[float(x) for x in a.tau_scales.split(",") if x]); RR_CFG.update(q=a.rr_q, dim=a.rr_dim, layers=a.rr_layers, train=True, q_src=a.rr_qsrc, q_first=a.q_first, init=a.rr_init, len_prior=bool(a.len_prior), no_st=bool(a.no_st), feat=a.rr_feat, raw=bool(a.raw), raw_tau=a.raw_tau, indep=bool(a.rr_indep), share=bool(a.rr_share))
    md = MD(a.arch, a.init or INIT[a.arch]); m = md.m; m.train()
    if a.arch == "ours":
        md.kmax = a.kmax  # ours: up to ceil(n/2) vectors per passage (merge from r2)
    rows = [json.loads(l) for l in open(a.train)]; rng = random.Random(0); rng.shuffle(rows)
    if a.answers:  # distillation targets from the uncompressed backbone (scripts/qa_teacher.py --multi_doc), not Mistral
        A = {o["id"]: o["target"] for o in map(json.loads, open(a.answers))}
        rows = [dict(r, target=A[r["id"]]) for r in rows if r["id"] in A]
        print(f"teacher targets for {len(rows)} rows ({a.answers})", flush=True)
    ps, px = md.params(a.freeze_reader)
    gx = [{"params": px, "lr": a.lr_extra}] if px else []
    if px and a.lr_new > 0:  # 12-03: the allocator's NEW layers (input projections, unit embedding, head) learn faster than its pretrained body
        new = [q for n_, q in md.extra.named_parameters() if not n_.startswith("bert.")]; old = [q for n_, q in md.extra.named_parameters() if n_.startswith("bert.")]
        gx = [{"params": old, "lr": a.lr_extra}, {"params": new, "lr": a.lr_new}]
    if a.tau_w > 0:  # only the concentration head learns; the allocator's ranking stays exactly as trained
        for q in md.extra.parameters():
            q.requires_grad_(False)
        for q in md.extra.tau_head.parameters():
            q.requires_grad_(True)
        md.extra.eval(); ps = []; gx = [{"params": list(md.extra.tau_head.parameters()), "lr": a.lr_new or 1e-3}]
    opt = torch.optim.AdamW(([{"params": ps, "lr": a.lr}] if ps else []) + gx, weight_decay=0.0)
    if a.freeze_reader:
        m.eval()  # frozen reader: no dropout
    steps = a.max_steps if a.cycle else min(a.max_steps, len(rows) // (a.bs * a.accum)); sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 20) * max(0.0, 1 - s / steps))
    os.makedirs(a.out, exist_ok=True); log = open(os.path.join(a.out, "train_log.tsv"), "a"); t0 = time.time(); it = 0
    for step in range(steps):
        tot = {"gen": 0.0, "rank": 0.0}
        for _ in range(a.accum):
            j = (it * a.bs) % len(rows); batch = rows[j:j + a.bs]; it += 1  # --cycle: wrap around (> 1 epoch)
            mems, kss, rl, mvl = [], [], 0.0, 0.0
            for r in batch:
                tau = rng.choice(TAUS); teach = (([1.0 if x else 0.0 for x in r["gold"]] if md.rr["q"] in ("set", "minilm") else r.get("ce"))
                                                 if step < a.teacher_frac * steps else None)
                if MPERS:  # 12-03: a random overall budget per example (vectors per 128 tokens: 16 = r8 ... 2 = r64)
                    M_PER = rng.choice(MPERS)
                eps = None
                if QA_RATIOS:
                    md.cur_ratio = rng.choice(QA_RATIOS); mem, ks, s = md.mems(r, "ratio", tau)
                elif a.bon > 0 and teach is None:
                    # 12-03: "sample several whole allocations and follow the one with the lowest loss". N candidates =
                    # z(s) + sigma u_n (n = 0: no noise); QA loss of each (no grad, one batched pass); target share = softmax(z_n / tau)
                    # of the best candidate (--bon_T 0, hard) or their softmax(-L / bon_T)-weighted mean; allocator: CE to it.
                    K_ = len(r["docs"]); noise = [torch.zeros(K_)] + [a.bon_sigma * torch.randn(K_) for _ in range(a.bon - 1)]
                    j = rng.randrange(a.bon); mem, ks, s = md.mems(r, "alloc", tau, None, noise[j])  # reader: one random candidate
                    RAW = bool(md.rr.get("raw")); nz = (lambda x: x) if RAW else zstd; tb = md.rr.get("raw_tau", 1.0) if RAW else tau
                    zc = [nz(s.detach().float().cpu()) + e for e in noise]; Lm = md.mv_losses(r, tb, chunk=8, cands=zc, zscore=not RAW).cpu()
                    w = F.one_hot(Lm.argmin(), a.bon).float() if a.bon_T <= 0 else F.softmax(-(Lm - Lm.mean()) / a.bon_T, 0)
                    tgt = sum(wi * F.softmax(nz(z) / tb, 0) for wi, z in zip(w, zc)).to(s.device)
                    mvl = mvl - (tgt * F.log_softmax(nz(s.float()) / tb, 0)).sum()
                    tot["mvs"] = tot.get("mvs", 0.0) + float(Lm.max() - Lm.min()) / a.accum
                    tot["mvg"] = tot.get("mvg", 0.0) + float(Lm[0] - Lm.min()) / a.accum  # log: how much better the best candidate is than the current allocation
                elif a.tau_w > 0 and teach is None:
                    # 12-04 QA loss -> ONE number per question (make the temperature trainable). The ranking (allocator scores) is frozen;
                    # QA loss of the same scores at each temperature multiplier (one batched no-grad pass) -> soft target over the multipliers.
                    mem, ks, s = md.mems(r, "alloc", tau); scs = md.rr["tau_scales"]; rt = md.rr.get("raw_tau", 1.0)
                    sp = ans_span(md, r) if a.qa_span else None
                    if not (a.qa_span and sp is None):  # --qa_span: QA loss only on the answer tokens; questions whose teacher sentence lacks the answer give no signal
                        Lm = md.mv_losses(r, 1.0, chunk=5, cands=[s.detach().float().cpu() / (rt * c) for c in scs], zscore=False, span=sp)
                        tgt = F.softmax(-(Lm - Lm.min()) / a.tau_T, 0)
                        mvl = mvl - (tgt.to(md.tau_lg.device) * F.log_softmax(md.tau_lg, 0)).sum()
                        tot["mvs"] = tot.get("mvs", 0.0) + float(Lm.max() - Lm.min()) / a.accum
                        tot["mvg"] = tot.get("mvg", 0.0) + math.log2(scs[int(Lm.argmin())]) / a.accum  # log only: log2 of the best multiplier
                elif a.mv_tau > 0 and teach is None:
                    # reader: trained on the allocator's own allocation + exploration noise; allocator: listwise on the marginal values
                    mem, ks, s = md.mems(r, "alloc", tau, None, a.mv_sigma * torch.randn(len(r["docs"])))
                    sp = ans_span(md, r) if a.qa_span else None
                    Lm = md.mv_losses(r, a.mv_tau, span=sp); mv_t = F.softmax(-(Lm - Lm.mean()) / a.mv_T, 0)
                    if not (a.qa_span and sp is None):
                        mvl = mvl + (lambda_loss(s, Lm, a.mv_margin, a.mv_lambda) if a.mv_lambda else -(mv_t * F.log_softmax(s.float(), 0)).sum())
                    tot["mvg"] = tot.get("mvg", 0.0) + float(bool(r["gold"][int(Lm.argmin())])) / a.accum  # log only: is the best unit a gold one?
                    tot["mvs"] = tot.get("mvs", 0.0) + float(Lm.max() - Lm.min()) / a.accum
                elif a.es_sigma > 0 and teach is None:
                    # 12-03 QA-only allocator signal without gold: antithetic score perturbation. Allocation from z(s) + sigma u
                    # (reader trained on it) and from z(s) - sigma u (no grad); d E[QA loss] / d z ~ (L+ - L-) / (2 sigma) u.
                    eps = torch.randn(len(r["docs"]))
                    mem, ks, s = md.mems(r, "alloc", tau, None, a.es_sigma * eps)
                    with torch.no_grad():
                        mem2, ks2, _ = md.mems(r, "alloc", tau, None, -a.es_sigma * eps)
                        d2 = md.dec_batch([r], [ks2], gen=False); m._use("decoder")
                        l2 = float(m.model(inputs_embeds=m.decoder_embeds(d2["dec_ids"], mem2), attention_mask=d2["dec_mask"], labels=d2["labels"]).loss)
                    del mem2
                else:
                    nz_ = a.alloc_noise * torch.randn(len(r["docs"])) if a.alloc_noise > 0 and teach is None else None  # 12-10 joint: reader sees varied allocations
                    mem, ks, s = md.mems(r, "alloc" if a.arch != "oscar" else "uniform", tau, teach, nz_)
                mems.append(mem); kss.append(ks)
                if s is not None:
                    if md.rr["q"] in ("set", "minilm"):  # listwise: the gold passages should get the probability mass
                        g = torch.tensor([float(x) for x in r["gold"]], device=s.device)
                        ls_ = F.log_softmax(s.float(), 0); cover = -(ls_ * g).sum() / g.sum().clamp(min=1)  # every gold unit gets mass (multi-hop: all are needed)
                        # 12-03 --rank_mil (TQA-like pools have MANY gold passages): "any one gold is enough" = -log sum_gold p (multi-instance),
                        # mixed with the cover loss by --rank_mil in [0, 1]
                        if a.rank_lambda and g.sum() > 0:  # 12-04: LambdaLoss (NDCG-Loss2 weights) on the gold labels instead of the listwise softmax
                            cover = lambda_loss(s, -g, 0.5, a.rank_lambda)
                        anyg = -torch.logsumexp(ls_.masked_fill(g <= 0, float("-inf")), 0) if g.sum() > 0 else cover
                        # 12-03 --kd_w: distil the MiniLM TEXT reranker's scores (row["ce"], no gold needed) into the allocator: listwise CE to softmax(ce / kd_T)
                        if a.kd_w > 0 and a.kd_field not in r:  # 12-10 joint: rows without teacher scores train the reader only
                            continue
                        kdv = torch.tensor(r[a.kd_field], device=s.device).float() if a.kd_w > 0 else None
                        # 12-04 --kd_field dast_a: a share over passages (decoder attention). --kd_z: target = softmax(z-score(field) / kd_T) = the allocation the
                        # teacher was EVALUATED with (the raw shares are much flatter: top share 2.8x uniform vs 6.6x); otherwise log of the share
                        kdv = (zstd(kdv) if a.kd_z else (torch.log(kdv + 1e-6) if a.kd_field != "ce" else kdv)) if a.kd_w > 0 else kdv
                        kd = -(F.softmax(kdv / a.kd_T, 0) * ls_).sum() if a.kd_w > 0 else 0.0
                        rl = rl + 10 * (a.gold_w * ((1 - a.rank_mil) * cover + a.rank_mil * anyg) + a.kd_w * kd)  # x10: compensates the 0.1 weight below
                    else:
                        rl = rl + F.mse_loss(zstd(s.float()), zstd(torch.tensor(r["ce"], device=s.device)))
            d = md.dec_batch(batch, kss, gen=False); m._use("decoder")
            emb = m.decoder_embeds(d["dec_ids"], torch.cat(mems, 0))
            gl = a.qa_w * m.model(inputs_embeds=emb, attention_mask=d["dec_mask"], labels=d["labels"]).loss  # --qa_w 0: reconstruction-only stage (QGC pretraining)
            rw = a.rank_w if step < a.rank_frac * steps else 0.0  # 12-03 --rank_frac: gold supervision only as a WARM-UP, then QA loss alone
            if a.arch == "qgc" and a.qgc_recon_w > 0:  # reconstruction of a few passages from their own vectors (bs 1)
                qrec = md.qgc_recon(batch[0], mems[0], kss[0], rng); gl = gl + a.qgc_recon_w * qrec; tot["rec"] = tot.get("rec", 0.0) + qrec.item() / a.accum
            loss = (gl + rw * rl / len(batch)) / a.accum  # --rank_w 0 = QA loss only (no gold / MiniLM supervision)
            if torch.is_tensor(mvl):
                loss = loss + a.mv_w * mvl / len(batch) / a.accum; tot["mv"] = tot.get("mv", 0.0) + mvl.item() / len(batch) / a.accum
            if eps is not None:  # surrogate whose gradient w.r.t. z(s) is the perturbation estimate (bs 1)
                dl = (gl.item() - l2) / (2 * a.es_sigma); pol = dl * (eps.to(s.device) * zstd(s.float())).sum()
                loss = loss + a.es_w * pol / a.accum; tot["dl"] = tot.get("dl", 0.0) + abs(gl.item() - l2) / a.accum
            if a.align_w > 0 and getattr(md, "_align", None) is not None:  # bs 1: this row's alignment term (logged in the rec column)
                loss = loss + a.align_w * md._align / a.accum; tot["rec"] = tot.get("rec", 0.0) + md._align.item() / a.accum; md._align = None
            if a.recon_w > 0:  # bs 1: md.last = this row's store; one backward so the compressor graph is shared by both losses
                rec = md.recon_loss(rng.choice(REC_RATIOS), rng); loss = loss + a.recon_w * rec / a.accum
                tot["rec"] = tot.get("rec", 0.0) + rec.item() / a.accum
            if loss.requires_grad:  # all-frozen runs (tau head only) have examples without any trainable signal
                loss.backward()
            tot["gen"] += gl.item() / a.accum; tot["rank"] += float(rl) / len(batch) / a.accum
        torch.nn.utils.clip_grad_norm_(ps + px, 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        log.write(f"{step}\t{tot['gen']:.4f}\t{tot['rank']:.4f}\t{tot.get('rec', 0.0):.4f}\n"); log.flush()
        if step % 10 == 0:
            print(f"[{a.arch}] step {step}/{steps} gen {tot['gen']:.4f} rank {tot['rank']:.4f} rec {tot.get('rec', 0.0):.4f} |L+ - L-| {tot.get('dl', 0.0):.4f} mv {tot.get('mv', 0.0):.3f} best-is-gold {tot.get('mvg', 0.0):.2f} spread {tot.get('mvs', 0.0):.3f} ({(time.time() - t0) / (step + 1):.1f} s/step)", flush=True)
        if (step + 1) % a.save_steps == 0 or step + 1 == steps:
            md.save(os.path.join(a.out, "final" if step + 1 == steps else f"step-{step + 1}"))


@torch.no_grad()
def evaluate(a):
    global M_PER, M_MAX, STORE, LEN_BUDGET, RAW_OVR
    LEN_BUDGET = a.len_budget; RAW_OVR = a.raw_override; ALLOC_Z[0] = a.alloc_zscore; FUSE[0], FUSE[1] = a.fuse_field, a.fuse_w; RAW_TAU_EVAL[0] = a.raw_tau_eval
    M_PER = a.m_per; M_MAX = a.m_max; STORE = a.store  # eval budget per passage (8 = r16 for 128-token passages; 4 = r32, 2 = r64)
    md = MD(a.arch, a.eval); md.m.eval(); md.kmax = a.kmax if a.arch == "ours" else M_MAX
    modes = a.modes.split(",") if a.modes else {"ours": ["alloc", "uniform", "teacher"], "oscar": ["uniform"], "adamem": ["alloc", "uniform", "teacher"], "dast": ["uniform"], "qgc": ["alloc", "uniform"]}[a.arch]
    res = {}; DUMP = open(os.path.join(a.eval, f"dump_m{a.m_per}_n{a.n}" + ("" if a.store == "r1" or a.arch != "ours" else "_store" + a.store) + ".jsonl"), "a") if a.dump else None
    for t in a.tests.split(","):
        rows = [json.loads(l) for l in open(f"{a.test_dir}/test_{t}.jsonl")][: a.n]
        for mode0 in modes:
            # 12-04 "<mode>+sort": same vectors, but the passages are ORDERED best-first in the prompt (by the scores that made the
            # allocation: allocator scores for alloc / uniform, MiniLM for teacher / topN, gold for gold). Text rerankers get this for free.
            mode, srt = (mode0[:-5], True) if mode0.endswith("+sort") else (mode0, False)
            hits, gold_share, nvec = [], [], []
            for i in range(0, len(rows), a.gen_bs):
                rs = rows[i:i + a.gen_bs]; mems, kss = [], []
                for r in rs:
                    ov = r["ce"] if mode == "teacher" else ([1.0 if x else 0.0 for x in r["gold"]] if mode == "gold" else None)
                    sel = None
                    if mode.startswith("dast"):  # 12-04 DAST-style allocation: dastq / dastc (attention query-aware / context-only), suffix
                        # _p (perplexity only) / _a (attention only) / _dbl (their doubling re-allocation instead of our softmax allocation)
                        S_ = dast_scores(r, "dast_actx" if mode[4] == "c" else "dast_a", 0.0 if "_p" in mode else (1.0 if "_a" in mode else 0.5))
                        if mode.endswith("_dbl"):
                            sel = ("dbl", S_)
                        else:
                            ov = S_
                    if mode.startswith("ks:"):  # ks:<name>: the allocation stored in row["ks_<name>"]
                        sel = ("ks", r["ks_" + mode[3:]])
                    if mode.startswith("gk"):  # gk<k>: gold units k vectors each, the others at ratio 32
                        sel = ("gk", int(mode[2:]), [bool(x) for x in r["gold"]], 32)
                    if mode.startswith("ttop"):  # 12-11 (concentration vs keeping the rest): the soft teacher allocation, restricted to
                        # the teacher's top-N passages and rescaled to the full budget (topN = same passages, equal split; teacher = all passages)
                        ks0 = md.mems(r, "alloc", a.tau, r["ce"])[1]; top = set(sorted(range(len(r["docs"])), key=lambda j: -r["ce"][j])[: int(mode[4:])])
                        sel = ("ks", [k if j in top else 0 for j, k in enumerate(ks0)])
                    if mode.startswith("top"):  # topN: hard top-N by the MiniLM text reranker (row["ce"]), then compress only those
                        sel = sorted(range(len(r["docs"])), key=lambda j: -r["ce"][j])[: int(mode[3:])]
                    elif mode.startswith("atop"):  # atopN: hard top-N by the allocator's own scores
                        sc = md.mems(r, "alloc", a.tau)[2]; sel = torch.argsort(sc.float(), descending=True)[: int(mode[4:])].tolist()
                    mem, ks, sc_ = md.mems(r, mode if mode in ("uniform", "perm") else "alloc", a.tau, ov, None, sel)
                    if srt:
                        key = ov if ov is not None else (r["ce"] if mode.startswith("top") else sc_.float().tolist())
                        order = sorted(range(len(ks)), key=lambda j: -key[j]); parts = torch.split(mem, list(ks))
                        mem = torch.cat([parts[j] for j in order], 0); ks = [ks[j] for j in order]
                    mems.append(mem); kss.append(ks); nvec.append(sum(ks))
                    if "gold" in r and not srt:
                        gold_share.append(sum(k for k, g in zip(ks, r["gold"]) if g) / max(1, sum(ks)))
                d = md.dec_batch(rs, kss, gen=True); md.m._use("decoder")
                out = md.m.model.generate(inputs_embeds=md.m.decoder_embeds(d["dec_ids"], torch.cat(mems, 0)), attention_mask=d["dec_mask"],
                                          max_new_tokens=48, do_sample=False, pad_token_id=md.tok.pad_token_id)
                preds = [s.strip() for s in md.tok.batch_decode(out, skip_special_tokens=True)]
                hits += [float(match(p, r["answers"])) for p, r in zip(preds, rs)]
                if a.dump:
                    for p_, r_, k_ in zip(preds, rs, kss):
                        DUMP.write(json.dumps({"test": t, "mode": mode0, "id": r_["id"], "type": r_.get("type", ""), "hit": float(match(p_, r_["answers"])), "pred": p_, "ks": list(k_), "gold": r_.get("gold")}) + "\n")
            acc = sum(hits) / len(hits); gs = sum(gold_share) / max(1, len(gold_share))
            mode = mode0; res[f"{t}/{mode}"] = {"acc": acc, "gold_share": gs, "n": len(hits)}
            print(f"[{a.arch}] m_per {M_PER} tau {a.tau} kmax {md.kmax} {t:14s} {mode:8s} match {acc:.3f}  budget share on gold passages {gs:.3f}  vectors {sum(nvec) / max(1, len(nvec)):.0f}  (n {len(hits)})", flush=True)
    json.dump(res, open(os.path.join(a.eval, f"qaware_eval_m{a.m_per}_tau{a.tau}_k{a.kmax}_{a.tests.replace(',', '+')}.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=["ours", "oscar", "adamem", "dast", "qgc"]); ap.add_argument("--out", default="")
    ap.add_argument("--train", default="data/qaware/train.jsonl"); ap.add_argument("--answers", default="data/qaware/teacher_llama3b_train.jsonl"); ap.add_argument("--max_steps", type=int, default=400)
    ap.add_argument("--bs", type=int, default=4); ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--lr_extra", type=float, default=3e-4)
    ap.add_argument("--teacher_frac", type=float, default=0.3); ap.add_argument("--save_steps", type=int, default=100)
    ap.add_argument("--eval", default=""); ap.add_argument("--init", default="");
    ap.add_argument("--rr_q", default="comp", choices=["comp", "emb", "none", "set", "minilm"]); ap.add_argument("--rr_qsrc", default="text", choices=["text", "dec", "comp"]); ap.add_argument("--q_first", default="", choices=["", "first", "both"]); ap.add_argument("--rr_init", default=""); ap.add_argument("--rr_dim", type=int, default=1024); ap.add_argument("--rr_layers", type=int, default=4)
    ap.add_argument("--tests", default="nq20_gold0,nq20_gold9,nq20_gold19,hotpot")
    ap.add_argument("--n", type=int, default=500); ap.add_argument("--tau", type=float, default=1.0); ap.add_argument("--kmax", type=int, default=16); ap.add_argument("--modes", default=""); ap.add_argument("--taus", default="0.5,1,2"); ap.add_argument("--m_per", type=int, default=8); ap.add_argument("--m_max", type=int, default=16); ap.add_argument("--store", default="r2", choices=["r1", "r2", "r4", "r8"]); ap.add_argument("--test_dir", default="data/qaware"); ap.add_argument("--gen_bs", type=int, default=8)
    ap.add_argument("--qa_ratios", default=""); ap.add_argument("--cycle", action="store_true"); ap.add_argument("--rank_w", type=float, default=0.1); ap.add_argument("--freeze_reader", action="store_true"); ap.add_argument("--reinit_extra", action="store_true"); ap.add_argument("--recon_w", type=float, default=0.0); ap.add_argument("--recon_ratios", default="2,4,8,16,32,64")
    ap.add_argument("--joint_comp", action="store_true"); ap.add_argument("--alloc_noise", type=float, default=0.0)  # 12-10 joint compressor + vector scorer
    ap.add_argument("--rr_proj", default="linear", choices=["linear", "mlp"])
    ap.add_argument("--fuse_field", default=""); ap.add_argument("--fuse_w", type=float, default=1.0)
    ap.add_argument("--rr_feat", default="r16", choices=["r16", "r8", "r4", "tok", "pool4"]); ap.add_argument("--m_pers", default=""); ap.add_argument("--len_prior", action="store_true"); ap.add_argument("--no_st", action="store_true")
    ap.add_argument("--es_sigma", type=float, default=0.0); ap.add_argument("--es_w", type=float, default=1.0); ap.add_argument("--lr_new", type=float, default=0.0); ap.add_argument("--rank_frac", type=float, default=1.0)
    ap.add_argument("--qa_span", action="store_true", help="QA signal (tau head / marginal value) from the gold-answer tokens inside the teacher sentence only")
    ap.add_argument("--tau_scales", default="", help="e.g. 0.25,0.5,1,2,4: per-question temperature multipliers for the concentration head")
    ap.add_argument("--tau_w", type=float, default=0.0); ap.add_argument("--tau_T", type=float, default=0.1)
    ap.add_argument("--oscar_rr", action="store_true", help="--arch oscar: add and train the <RERANK> score head")
    ap.add_argument("--rank_lambda", default="", help="ndcg2 | rank | none: LambdaLoss with binary gold gains for the allocator's ranking loss")
    ap.add_argument("--raw_tau_eval", type=float, default=0.0)
    ap.add_argument("--align_w", type=float, default=0.0, help="12-11: weight of the projector-to-word-embedding alignment loss (MiniLM vector scorer, r4/r8/r16 view)")
    ap.add_argument("--kd_z", action="store_true"); ap.add_argument("--qgc_recon_w", type=float, default=0.0); ap.add_argument("--qa_w", type=float, default=1.0)
    ap.add_argument("--kd_field", default="ce", help="row field distilled by --kd_w: ce (MiniLM reranker logits) | dast_a (decoder attention share, from dast_scores.py --train_out)")
    ap.add_argument("--mv_lambda", default="", help="ndcg2 | rank | none: LambdaLoss on the marginal values instead of the listwise softmax target"); ap.add_argument("--mv_margin", type=float, default=0.02)
    ap.add_argument("--mv_tau", type=float, default=0.0); ap.add_argument("--mv_T", type=float, default=0.05); ap.add_argument("--mv_w", type=float, default=1.0); ap.add_argument("--mv_sigma", type=float, default=0.5)
    ap.add_argument("--dump", action="store_true"); ap.add_argument("--len_budget", action="store_true"); ap.add_argument("--raw_override", action="store_true"); ap.add_argument("--alloc_zscore", action="store_true"); ap.add_argument("--freeze_enc", action="store_true"); ap.add_argument("--rank_mil", type=float, default=0.0); ap.add_argument("--kd_w", type=float, default=0.0); ap.add_argument("--kd_T", type=float, default=2.0); ap.add_argument("--gold_w", type=float, default=1.0); ap.add_argument("--raw", action="store_true"); ap.add_argument("--rr_indep", action="store_true"); ap.add_argument("--rr_share", action="store_true"); ap.add_argument("--raw_tau", type=float, default=1.0); ap.add_argument("--bon", type=int, default=0); ap.add_argument("--bon_sigma", type=float, default=1.0); ap.add_argument("--bon_T", type=float, default=0.0)
    a = ap.parse_args()
    evaluate(a) if a.eval else train(a)
