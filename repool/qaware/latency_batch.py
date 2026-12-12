"""Throughput under concurrency (2026-12-03): batch 1 hides the gap. Token states and coarse vectors are stored, so the query-time cost of the
re-poolable store is the scorer; OSCAR / AdaMem / QGC must compress on the spot. B questions served together, each with K
passages of n tokens, overall ratio r, G generated tokens. Untrained weights (cost only), one backbone for every method.
  full     : decoder reads question + K passages as text
  pisco    : vectors stored offline (query-agnostic), decoder only
  oscar    : per query, backbone (all layers / first 8) over [question ; passage ; m <MEM>] for each of the K passages
  adamem   : OSCAR with 2m <MEM> + <RERANK>, softmax allocation, keep the first k_i
  qgc      : 2 layers over [question ; passage], query-weighted pooling, 2 reviewing layers
  ours     : OFFLINE: token states of every passage + their ratio-16 view. QUERY: MiniLM-architecture allocator (22M) over
             [question text ; K x n/16 stored coarse vectors] -> length-aware allocation -> mean-pool the stored token states -> MLP
Reports seconds per batch and questions / second (prep + prefill + G tokens), and the prep share.
usage: python product/qaware/latency_batch.py [--B 1,8,16,32] [--K 20] [--gen 32,8]"""
import argparse, json, os, statistics, sys, time
import torch
import torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arch import allocate
from minilm_alloc import MiniLMAllocator, TOK
from transformers import AutoModelForCausalLM, AutoTokenizer


def timeit(fn, warm=2, rep=5):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(rep):
        torch.cuda.synchronize(); t = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="unsloth/Llama-3.2-3B-Instruct"); ap.add_argument("--B", default="1,8,16,32"); ap.add_argument("--K", type=int, default=20)
    ap.add_argument("--doc_len", type=int, default=128); ap.add_argument("--ratio", type=int, default=16); ap.add_argument("--gen", default="32,8")
    ap.add_argument("--methods", default="ours,pisco,qgc,oscar_l8,oscar,adamem,full");
    # 12-10 v2: --doc_len 160, AdaMem computes --adamem_mem <MEM> per passage (64 in v2) before keeping k_i; new methods adamem_l8, rerank_monot5, grad_own
    ap.add_argument("--adamem_mem", type=int, default=0); ap.add_argument("--ans_tok", type=int, default=16); ap.add_argument("--out", default="results/qaware_latency_batch.jsonl")
    a = ap.parse_args(); dev = "cuda"; K, n, r = a.K, a.doc_len, a.ratio; m = n // r; Bud = K * m
    tok = AutoTokenizer.from_pretrained(a.backbone)
    model = AutoModelForCausalLM.from_pretrained(a.backbone, torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    D = model.config.hidden_size; emb = model.get_input_embeddings(); layers = model.model.layers
    conn = nn.Sequential(nn.Linear(D, 4096), nn.ReLU(), nn.Linear(4096, D)).to(dev, torch.bfloat16); len_emb = nn.Embedding(65, D).to(dev, torch.bfloat16)
    rr_head = nn.Linear(D, 1).to(dev, torch.bfloat16); AL = MiniLMAllocator(D, q_src="text").to(dev, torch.bfloat16).eval()
    MEM = tok.convert_tokens_to_ids("<|reserved_special_token_0|>"); RER = tok.convert_tokens_to_ids("<|reserved_special_token_1|>")
    Q = "Which American film director directed the 2016 film Doctor Strange?"
    from transformers import AutoModelForSequenceClassification
    CE = AutoModelForSequenceClassification.from_pretrained(TOK).to(dev, torch.bfloat16).eval()  # 12-04: the off-the-shelf TEXT reranker (same size as our allocator)
    q1 = tok(Q, add_special_tokens=False, return_tensors="pt").input_ids.to(dev); qb1 = AutoTokenizer.from_pretrained(TOK)(Q, return_tensors="pt").input_ids.to(dev)
    rows = [json.loads(l) for l in open("data/processed/passages_bergen5_hotpotqa.jsonl")]
    stream = tok(" ".join(x["context"] for x in rows[:3000]), add_special_tokens=False).input_ids
    pre = tok("Answer the question using the documents.\nDocuments:", return_tensors="pt").input_ids.to(dev)
    post = tok("\nQuestion:", add_special_tokens=False, return_tensors="pt").input_ids.to(dev); tail = tok("\nAnswer:", add_special_tokens=False, return_tensors="pt").input_ids.to(dev)
    print(f"GPU {torch.cuda.get_device_name()}  K {K} x {n} tokens  ratio {r}  question {q1.shape[1]} tokens", flush=True)

    def sub(nl, **kw):  # first nl backbone layers
        full = model.model.layers; model.model.layers = layers[:nl] if nl else full
        try:
            return model.model(**kw).last_hidden_state
        finally:
            model.model.layers = full

    out = open(a.out, "a")
    for B in [int(x) for x in a.B.split(",")]:
        docs = torch.tensor([stream[i * n:(i + 1) * n] for i in range(B * K)], device=dev)  # [B K, n]
        q_ids = q1.expand(B, -1); qb = qb1.expand(B, -1); Lq = q1.shape[1]; res = {"B": B, "K": K, "doc_len": n, "ratio": r}
        with torch.no_grad():
            # ---- offline (not timed): token states + ratio-16 view (ours), fixed-ratio vectors (pisco)
            H = torch.cat([model.model(input_ids=docs[i:i + 64]).last_hidden_state for i in range(0, B * K, 64)])  # [B K, n, D]
            C16 = H.view(B, K, n // 16, 16, D).mean(3)                                                                # [B, K, n/16, D]
            pisco_mem = conn(H.view(B * K, m, r, D).mean(2)).reshape(B, Bud, D)

            def p_ours(sc=None):
                sc = AL(C16, qb).float().cpu() if sc is None else sc               # one allocator pass for the whole batch
                seg = torch.empty(B * K, n, dtype=torch.long); nseg = 0; lens = []
                for b in range(B):                                                 # allocation + chunk layout: integer bookkeeping on CPU
                    for i, k in enumerate(allocate(sc[b], Bud, tau=0.3, k_min=0, k_max=n, prior=[n] * K)):
                        if k == 0:
                            seg[b * K + i] = -1; continue
                        qq, rem = divmod(n, k); sz = [qq + 1] * rem + [qq] * (k - rem)
                        seg[b * K + i] = torch.repeat_interleave(torch.arange(nseg, nseg + k), torch.tensor(sz)); nseg += k; lens += sz
                seg = seg.to(dev).view(-1); keep = seg >= 0                        # pooling AFTER the allocation, from the stored token states
                v = torch.zeros(nseg, D, device=dev, dtype=H.dtype).index_add_(0, seg[keep], H.view(-1, D)[keep])
                ln = torch.tensor(lens, device=dev)
                return conn(v / ln[:, None].to(v.dtype) + len_emb(ln.clamp(max=64))).view(B, Bud, D)

            def p_oscar(nl=0):
                x = torch.cat([q_ids.repeat_interleave(K, 0), docs, torch.full((B * K, m), MEM, device=dev)], 1)
                return conn(sub(nl, input_ids=x)[:, -m:]).reshape(B, Bud, D)

            def p_adamem(nl=0):
                mm = a.adamem_mem or 2 * m
                x = torch.cat([q_ids.repeat_interleave(K, 0), docs, torch.full((B * K, mm), MEM, device=dev), torch.full((B * K, 1), RER, device=dev)], 1)
                hh = sub(nl, input_ids=x); sc = rr_head(hh[:, -1]).float().view(B, K).cpu(); mem = []
                for b in range(B):
                    mem += [hh[b * K + i, -mm - 1:-mm - 1 + k] for i, k in enumerate(allocate(sc[b], Bud, tau=1.0, k_min=0, k_max=mm)) if k > 0]
                return conn(torch.cat(mem, 0)).view(B, Bud, D)

            def p_qgc():
                x = torch.cat([q_ids.repeat_interleave(K, 0), docs], 1); hh = sub(2, input_ids=x)
                hq, hd = hh[:, :Lq].mean(1, keepdim=True), hh[:, Lq:]
                w = torch.softmax((hd * hq).sum(-1).view(B * K, m, r).float(), -1).to(hd.dtype); g = (w[..., None] * hd.view(B * K, m, r, D)).sum(2)
                rv = sub(2, inputs_embeds=torch.cat([emb(q_ids.repeat_interleave(K, 0)), hd, g], 1))[:, -m:]
                return conn(rv).reshape(B, Bud, D)

            def p_dast():
                # 12-04 DAST-style query-aware allocation on the same store (add its time cost). The perplexity term is query-agnostic
                # (offline). The attention term needs ONE extra decoder pass over the uniformly compressed passages + question (here a plain
                # forward WITHOUT returning attention maps = a lower bound of its cost), then the same pooling as ours, then the real decoding.
                Eu = torch.cat([emb(pre).expand(B, -1, -1), pisco_mem, emb(post).expand(B, -1, -1), emb(q_ids), emb(tail).expand(B, -1, -1)], 1)
                model.model(inputs_embeds=Eu, attention_mask=torch.ones(Eu.shape[:2], device=dev, dtype=torch.long))
                return p_ours(torch.randn(B, K))

            def p_dast_att():
                # the same, but really extracting the attention maps as dast_scores.py does (eager attention, all layers and heads,
                # last position -> each passage's vectors) = the straightforward implementation; "dast" above is the lower bound
                Eu = torch.cat([emb(pre).expand(B, -1, -1), pisco_mem, emb(post).expand(B, -1, -1), emb(q_ids), emb(tail).expand(B, -1, -1)], 1)
                model.set_attn_implementation("eager")
                try:
                    o = model.model(inputs_embeds=Eu, attention_mask=torch.ones(Eu.shape[:2], device=dev, dtype=torch.long), output_attentions=True)
                    att = torch.stack([x[:, :, -1].float().mean(1) for x in o.attentions]).mean(0)          # [B, T]
                    p0 = pre.shape[1]; sc = att[:, p0:p0 + Bud].reshape(B, K, Bud // K).sum(2).cpu()
                finally:
                    model.set_attn_implementation("sdpa")
                return p_ours(torch.log(sc + 1e-9))

            def p_rerank_text():
                # text cross-encoder reranker (MiniLM-L6, 22M) over [question; passage TEXT] for every passage (B K sequences of ~13 + n tokens),
                # then the same allocation + pooling as ours. Token ids are arbitrary (timing only).
                x = torch.cat([qb.repeat_interleave(K, 0), (docs % 30000).clamp(min=1000)], 1)
                sc = torch.cat([CE(input_ids=x[i:i + 640]).logits.float().view(-1) for i in range(0, B * K, 640)]).view(B, K).cpu()
                return p_ours(sc)

            def p_ours_qwen():
                # 12-05 Qwen3-Reranker-0.6B ARCHITECTURE as the allocator on stored vectors (qwen_alloc.py): one sequence per passage =
                # reranker prompt (~75 tokens incl. the question) + the passage's n / 16 coarse vectors. Timing only (random inputs of that shape).
                if not hasattr(p_ours_qwen, "m"):
                    from transformers import AutoModelForCausalLM
                    p_ours_qwen.m = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-Reranker-0.6B", torch_dtype=torch.bfloat16).to(dev).eval()
                qm = p_ours_qwen.m; L = 75 + Lq + n // 16; x = torch.randn(B * K, L, qm.config.hidden_size, device=dev, dtype=torch.bfloat16) * 0.02
                sc = torch.cat([qm.lm_head(qm.model(inputs_embeds=x[i:i + 640]).last_hidden_state[:, -1])[:, :2].float().sum(-1) for i in range(0, B * K, 640)]).view(B, K).cpu()  # head on the last position only
                return p_ours(sc)

            def p_rerank_monot5():
                # 12-10: monoT5-large (770M) text reranker: encoder over "Query: q Document: d Relevant:" for every passage + one decoder
                # step, score = logit(true) - logit(false); then the same allocation + pooling as ours. Random token ids (timing only).
                if not hasattr(p_rerank_monot5, "m"):
                    from transformers import T5ForConditionalGeneration
                    p_rerank_monot5.m = T5ForConditionalGeneration.from_pretrained("castorini/monot5-large-msmarco-10k", torch_dtype=torch.bfloat16).to(dev).eval()
                tm = p_rerank_monot5.m; L = 8 + Lq + n; x = torch.randint(100, 30000, (B * K, L), device=dev)
                outs = []
                for i in range(0, B * K, 160):
                    xb = x[i:i + 160]; dec = torch.full((xb.shape[0], 1), tm.config.decoder_start_token_id, device=dev)
                    lg = tm(input_ids=xb, decoder_input_ids=dec).logits[:, 0].float(); outs.append(lg[:, 1176] - lg[:, 6136])
                return p_ours(torch.cat(outs).view(B, K).cpu())

            def p_t5_vec():
                # 12-11 (a reranker that reads the stored vectors): T5-large (monoT5 size) as the allocator over "Query: q Document:
                # <the passage's n/16 stored vectors> Relevant:" (t5_alloc.py), one sequence per passage + one decoder step. Random inputs
                # of that shape (timing only); the input projector (D -> d) is included.
                if not hasattr(p_t5_vec, "m"):
                    from transformers import T5ForConditionalGeneration
                    p_t5_vec.m = T5ForConditionalGeneration.from_pretrained("castorini/monot5-large-msmarco-10k", torch_dtype=torch.bfloat16).to(dev).eval()
                    d = p_t5_vec.m.config.d_model; p_t5_vec.p = torch.nn.Sequential(torch.nn.LayerNorm(D), torch.nn.Linear(D, 4 * d), torch.nn.GELU(), torch.nn.Linear(4 * d, d)).to(dev, torch.bfloat16)
                tm = p_t5_vec.m; te = tm.get_input_embeddings(); nv = n // 16
                head = te(torch.randint(100, 30000, (B * K, 8 + Lq), device=dev)); u = p_t5_vec.p(C16.reshape(B * K, nv, D).to(torch.bfloat16))
                x = torch.cat([head, u, te(torch.randint(100, 30000, (B * K, 4), device=dev))], 1); outs = []
                for i in range(0, B * K, 160):
                    xb = x[i:i + 160]; dec = torch.full((xb.shape[0], 1), tm.config.decoder_start_token_id, device=dev)
                    lg = tm(inputs_embeds=xb, decoder_input_ids=dec).logits[:, 0].float(); outs.append(lg[:, 1176] - lg[:, 6136])
                return p_ours(torch.cat(outs).view(B, K).cpu())

            def p_grad_own():
                # 12-10: reader's own-answer gradient: the reader generates its answer from the uniformly compressed passages (ans_tok
                # tokens), then one forward + backward of that answer's loss w.r.t. the passage vectors -> scores -> ours.
                Eu = torch.cat([emb(pre).expand(B, -1, -1), pisco_mem, emb(post).expand(B, -1, -1), emb(q_ids), emb(tail).expand(B, -1, -1)], 1)
                am = torch.ones(Eu.shape[:2], device=dev, dtype=torch.long)
                ans = model.generate(inputs_embeds=Eu, attention_mask=am, max_new_tokens=a.ans_tok, min_new_tokens=a.ans_tok, do_sample=False, pad_token_id=tok.eos_token_id)[:, -a.ans_tok:]
                with torch.enable_grad():
                    Ev = Eu.detach().clone().requires_grad_(True); Ef = torch.cat([Ev, emb(ans)], 1)
                    lab = torch.full(Ef.shape[:2], -100, device=dev, dtype=torch.long); lab[:, -a.ans_tok:] = ans
                    model(inputs_embeds=Ef, labels=lab).loss.backward()
                    p0 = pre.shape[1]; sc = Ev.grad[:, p0:p0 + Bud].float().norm(dim=-1).view(B, K, Bud // K).sum(2).cpu()
                return p_ours(sc)

            methods = {"t5_vec": p_t5_vec, "rerank_monot5": p_rerank_monot5, "grad_own": p_grad_own, "adamem_l8": lambda: p_adamem(8), "ours_qwen": p_ours_qwen, "rerank_text": p_rerank_text, "dast_att": p_dast_att, "dast": p_dast, "ours": p_ours, "pisco": lambda: pisco_mem, "qgc": p_qgc, "oscar_l8": lambda: p_oscar(8), "oscar": p_oscar, "adamem": p_adamem,
                       "full": lambda: emb(docs.view(B, K * n))}
            for name in a.methods.split(","):
                prep = methods[name]
                try:
                    t_prep = timeit(prep); mem = prep()
                    E = torch.cat([emb(pre).expand(B, -1, -1), mem, emb(post).expand(B, -1, -1), emb(q_ids), emb(tail).expand(B, -1, -1)], 1)
                    am = torch.ones(E.shape[:2], device=dev, dtype=torch.long); res[name] = {"prep_s": t_prep, "dec_len": E.shape[1]}
                    msg = f"B={B:2d} {name:9s} prep {1000 * t_prep:8.1f} ms | decoder input {E.shape[1]:5d}"
                    for G in [int(x) for x in a.gen.split(",")]:
                        t = timeit(lambda: (prep(), model.generate(inputs_embeds=E, attention_mask=am, max_new_tokens=G, min_new_tokens=G, do_sample=False, pad_token_id=tok.eos_token_id)), warm=1, rep=3)
                        res[name][f"total_s_g{G}"] = t; msg += f" | {G:2d} tok: {1000 * t:8.1f} ms = {B / t:6.1f} q/s (prep {100 * t_prep / t:4.1f}%)"
                    print(msg, flush=True)
                except torch.OutOfMemoryError:
                    print(f"B={B:2d} {name:9s} OOM", flush=True); torch.cuda.empty_cache()
        out.write(json.dumps(res) + "\n"); out.flush()


if __name__ == "__main__":
    main()
