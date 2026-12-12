"""12-04 (is the 22M allocator too small / does scoring on COMPRESSED vectors hurt?). Text rerankers as scorers; the scores replace
row["ce"] in a copy of the test file, so train_md's teacher / topN modes use them unchanged.
  --scorer qwen   : Qwen/Qwen3-Reranker-0.6B off the shelf (yes / no logit difference, the model card's prompt)   -> test_<t>_qw.jsonl
  --scorer monot5 --model castorini/monot5-{base,large,3b}-msmarco-10k : off the shelf, MS MARCO only (same data as the MiniLM cross-encoder);
                    score = logit("true") - logit("false") at the first decoder step, prompt "Query: q Document: d Relevant:"  -> test_<t>_<tag>.jsonl
  --scorer crossenc --model cross-encoder/ms-marco-MiniLM-L12-v2 : any off-the-shelf sentence-transformers cross-encoder  -> test_<t>_<tag>.jsonl
  (12-07, replace the Qwen reranker by rerankers trained on the same data as MiniLM; passages cut to the compressor's 128 tokens)
  --scorer minilm : MiniLM-L6 cross-encoder on [question; passage TEXT], trained HERE on the same 19.2k training rows and gold labels as
                    our vector allocator (same init nreimers/MiniLM-L6-H384-uncased, same listwise loss or --loss lambda)  -> test_<t>_<tag>.jsonl
Prints ranking metrics (gold hit@1, recall@2, MRR) per test set."""
import argparse, json, os, random, sys
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer
ap = argparse.ArgumentParser(); ap.add_argument("--scorer", default="qwen"); ap.add_argument("--tests", default="nq_shuf,tqa_shuf,hqa_shuf"); ap.add_argument("--n", type=int, default=1000)
ap.add_argument("--loss", default="ce"); ap.add_argument("--tag", default="tm"); ap.add_argument("--steps", type=int, default=2400); ap.add_argument("--accum", type=int, default=8)
ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--train", default="data/qaware/qgc/train_shuf.jsonl"); ap.add_argument("--doc_tok", type=int, default=160)
ap.add_argument("--dir", default="data/qaware/qgc"); ap.add_argument("--model", default=""); ap.add_argument("--bs", type=int, default=20)
# 12-08: --in_file / --out_file / --field: score TRAINING rows (first --n) and store the scores in r[field] (teacher for allocator distillation)
ap.add_argument("--in_file", default=""); ap.add_argument("--out_file", default=""); ap.add_argument("--field", default="ce")
# 12-09 (distil TUNED text rerankers into the vector allocator): --finetune trains monoT5 on --train with the same listwise CE on gold as the
# MiniLM-ft scorer (score = logit(true) - logit(false)); cross-fitting = two runs on the two halves of kd (--train kd_a, --in_file kd_b and vice versa)
# 12-10 (train the TEXT reranker from the QA signal instead of a vector scorer): --target F = listwise KD to softmax(z(r[F]) / --kd_T)
# (e.g. F = dast_g, the gold-answer gradient share) instead of the gold-passage labels; --target "" keeps the gold labels.
ap.add_argument("--target", default=""); ap.add_argument("--kd_T", type=float, default=1.0)
ap.add_argument("--neg", type=int, default=0)  # 12-11 long docs: retrieval-style rows = all gold chunks + --neg negatives (half hardest by row["bm25"], half random); 0 = all chunks
ap.add_argument("--finetune", action="store_true"); ap.add_argument("--save_dir", default=""); ap.add_argument("--train_n", type=int, default=0)
a = ap.parse_args(); dev = "cuda"; D = a.dir


def sub_row(r, rng=random.Random(1)):
    """12-11: all gold chunks + a.neg negatives (half the hardest by BM25, half random). Keeps long-document rows small (OOM guard)."""
    if not a.neg or len(r["docs"]) <= a.neg + 1 or not any(r["gold"]):
        return r
    gi = [i for i, g in enumerate(r["gold"]) if g]; ni = [i for i, g in enumerate(r["gold"]) if not g]
    bm = r.get("bm25"); hard = sorted(ni, key=lambda i: -bm[i])[: a.neg // 2] if bm else []
    rest = [i for i in ni if i not in hard]; keep = sorted(gi + hard + rng.sample(rest, min(len(rest), a.neg - len(hard))))
    return dict(r, docs=[r["docs"][i] for i in keep], gold=[r["gold"][i] for i in keep])


def metrics(rows, key):
    h1 = r2 = mrr = n = 0
    for r in rows:
        g = [bool(x) for x in r["gold"]]
        if not any(g):
            continue
        o = sorted(range(len(g)), key=lambda j: -r[key][j]); n += 1
        h1 += g[o[0]]; r2 += sum(g[j] for j in o[:2]) / min(2, sum(g)); mrr += 1 / (1 + min(i for i, j in enumerate(o) if g[j]))
    return f"hit@1 {h1 / n:.3f} recall@2 {r2 / n:.3f} MRR {mrr / n:.3f} (n {n})"


if a.scorer == "qwen":
    N = "Qwen/Qwen3-Reranker-0.6B"; tok = AutoTokenizer.from_pretrained(N, padding_side="left"); m = AutoModelForCausalLM.from_pretrained(N, torch_dtype=torch.bfloat16).to(dev).eval()
    yes, no = tok.convert_tokens_to_ids("yes"), tok.convert_tokens_to_ids("no")
    pre = tok.encode("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n", add_special_tokens=False)
    suf = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    INS = "Given a web search query, retrieve relevant passages that answer the query"

    @torch.no_grad()
    def score(q, docs):
        ids = [pre + tok.encode(f"<Instruct>: {INS}\n<Query>: {q}\n<Document>: {d}", add_special_tokens=False)[:480] + suf for d in docs]
        L = max(map(len, ids)); x = torch.tensor([[tok.pad_token_id] * (L - len(i)) + i for i in ids], device=dev); am = torch.tensor([[0] * (L - len(i)) + [1] * len(i) for i in ids], device=dev)
        lg = m(input_ids=x, attention_mask=am).logits[:, -1].float(); return (lg[:, yes] - lg[:, no]).tolist()
    tag = "qw"
elif a.scorer in ("monot5", "crossenc"):
    llama = AutoTokenizer.from_pretrained("unsloth/Llama-3.2-3B-Instruct")
    cut = lambda d: llama.decode(llama(d, add_special_tokens=False).input_ids[: a.doc_tok])  # the same passages (first --doc_tok tokens) as the compressor sees
    tag = a.tag
    if a.scorer == "monot5":
        from transformers import T5ForConditionalGeneration
        tok = AutoTokenizer.from_pretrained(a.model); m = T5ForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.bfloat16).to(dev).eval()
        TRUE, FALSE = tok.encode("true", add_special_tokens=False)[0], tok.encode("false", add_special_tokens=False)[0]

        def raw(q, docs):
            x = tok([f"Query: {q} Document: {cut(d)} Relevant:" for d in docs], return_tensors="pt", padding=True, truncation=True, max_length=512).to(dev)
            dec = torch.full((x.input_ids.shape[0], 1), m.config.decoder_start_token_id, device=dev)
            lg = m(**x, decoder_input_ids=dec).logits[:, 0].float(); return lg[:, TRUE] - lg[:, FALSE]
        if a.finetune:
            m = m.float(); m.gradient_checkpointing_enable(); m.train()
            rows = [json.loads(l) for l in open(a.train)]; rows = rows[: a.train_n] if a.train_n else rows; random.Random(0).shuffle(rows)
            opt = torch.optim.AdamW(m.parameters(), lr=a.lr); tot = 0.0
            sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1.0, (t + 1) / 100) * max(0.0, 1 - t / max(1, a.steps)))
            for i in range(a.steps * a.accum):
                r = sub_row(rows[i % len(rows)])
                if a.target:  # 12-10: soft KD to the QA-gradient teacher (same as the MiniLM path)
                    t = torch.tensor([float(x) for x in r[a.target]], device=dev)
                    if t.std() == 0:
                        continue
                    g = F.softmax((t - t.mean()) / (t.std(unbiased=False) + 1e-6) / a.kd_T, 0)
                else:
                    g = torch.tensor([float(x) for x in r["gold"]], device=dev)
                    if g.sum() == 0:
                        continue
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    s = raw(r["question"], r["docs"]).float()
                loss = -(F.log_softmax(s, 0) * g).sum() / g.sum(); (loss / a.accum).backward(); tot += loss.item() / a.accum
                if (i + 1) % a.accum == 0:
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step(); opt.zero_grad(); st = (i + 1) // a.accum
                    if st % 100 == 0:
                        print(f"[text monot5 ft] step {st}/{a.steps} loss {tot / 100:.4f}", flush=True); tot = 0.0
            m = m.to(torch.bfloat16).eval()
            if a.save_dir:  # 12-09: keep the tuned weights (init of the T5 allocator)
                m.save_pretrained(a.save_dir); tok.save_pretrained(a.save_dir); print('saved', a.save_dir, flush=True)

        @torch.no_grad()
        def score(q, docs):
            out = []
            for i in range(0, len(docs), a.bs):
                x = tok([f"Query: {q} Document: {cut(d)} Relevant:" for d in docs[i:i + a.bs]], return_tensors="pt", padding=True, truncation=True, max_length=512).to(dev)
                dec = torch.full((x.input_ids.shape[0], 1), m.config.decoder_start_token_id, device=dev)
                lg = m(**x, decoder_input_ids=dec).logits[:, 0].float(); out += (lg[:, TRUE] - lg[:, FALSE]).tolist()
            return out
    else:
        tok = AutoTokenizer.from_pretrained(a.model); m = AutoModelForSequenceClassification.from_pretrained(a.model).to(dev).eval()

        @torch.no_grad()
        def score(q, docs):
            x = tok([q] * len(docs), [cut(d) for d in docs], return_tensors="pt", padding=True, truncation=True, max_length=512).to(dev)
            return m(**x).logits.squeeze(-1).float().tolist()
else:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    tok = AutoTokenizer.from_pretrained("cross-encoder/ms-marco-MiniLM-L6-v2"); llama = AutoTokenizer.from_pretrained("unsloth/Llama-3.2-3B-Instruct")
    m = AutoModelForSequenceClassification.from_pretrained(a.model or "nreimers/MiniLM-L6-H384-uncased", num_labels=1).to(dev)  # 12-10: --model = a trained text scorer (e.g. RL), score only with --steps 0
    cut = lambda d: llama.decode(llama(d, add_special_tokens=False).input_ids[: a.doc_tok])  # the same passages (first --doc_tok tokens) as the compressor sees

    def fwd(q, docs):
        b = tok([q] * len(docs), [cut(d) for d in docs], truncation="only_second", max_length=256, padding=True, return_tensors="pt").to(dev)
        return m(**b).logits.view(-1)

    def lam(s, g):  # LambdaLoss (Wang et al., CIKM 2018), NDCG-Loss2++ weights; g = binary labels or graded relevance (0..4)
        K = s.shape[0]; gap = g[:, None] - g[None, :]; w = (gap > 0).float()
        if a.target:  # graded: |G_i - G_j| with G = (2^rel - 1) / IDCG  (the ++ term of the paper)
            G = (2 ** g - 1); idcg = (G.sort(descending=True).values / torch.log2(torch.arange(2, K + 2, device=s.device).float())).sum().clamp(min=1e-6)
            w = w * ((G[:, None] - G[None, :]).abs() / idcg)
        rk = torch.empty(K, device=s.device); rk[s.detach().argsort(descending=True)] = torch.arange(1, K + 1, device=s.device).float()
        d = (rk[:, None] - rk[None, :]).abs().clamp(min=1); w = w * (1 / torch.log2(1 + d) - 1 / torch.log2(2 + d)).abs()
        return (w * F.softplus(-(s[:, None] - s[None, :]))).sum() / w.sum().clamp(min=1e-6)
    rows = [json.loads(l) for l in open(a.train)]; rows = rows[: a.train_n] if a.train_n else rows; random.Random(0).shuffle(rows); opt = torch.optim.AdamW(m.parameters(), lr=a.lr); m.train(); tot = 0.0
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1.0, (t + 1) / 100) * max(0.0, 1 - t / max(1, a.steps)))
    for i in range(a.steps * a.accum):
        r = sub_row(rows[i % len(rows)])
        if a.target:
            t = torch.tensor([float(x) for x in r[a.target]], device=dev)
            if t.std() == 0:
                continue
            if a.loss == "lambda":  # 12-10 (LambdaLoss with the QA signal as graded relevance): rel = 4 * t / max(t), in 0..4
                g = 4 * (t - t.min()) / (t.max() - t.min() + 1e-9)
            else:
                g = F.softmax((t - t.mean()) / (t.std(unbiased=False) + 1e-6) / a.kd_T, 0)  # soft KD target, sums to 1
        else:
            g = torch.tensor([float(x) for x in r["gold"]], device=dev)
            if g.sum() == 0:
                continue
        s = fwd(r["question"], r["docs"]).float()
        loss = lam(s, g) if a.loss == "lambda" else -(F.log_softmax(s, 0) * g).sum() / g.sum()
        (loss / a.accum).backward(); tot += loss.item() / a.accum
        if (i + 1) % a.accum == 0:
            opt.step(); sch.step(); opt.zero_grad(); st = (i + 1) // a.accum
            if st % 200 == 0:
                print(f"[text minilm {a.loss}] step {st}/{a.steps} loss {tot / 200:.4f}", flush=True); tot = 0.0
    m.eval(); tag = a.tag
    if a.save_dir and a.steps:  # 12-10: keep the text MiniLM (init of the RL scorer)
        m.save_pretrained(a.save_dir); tok.save_pretrained(a.save_dir); print('saved', a.save_dir, flush=True)

    @torch.no_grad()
    def score(q, docs):
        return fwd(q, docs).float().tolist()

if a.in_file:
    rows = [json.loads(l) for l in open(a.in_file)][: a.n]
    with open(a.out_file, "w") as f:
        for k, r in enumerate(rows):
            r[a.field] = [round(x, 4) for x in score(r["question"], r["docs"])]
            f.write(json.dumps(r) + "\n")
            if k % 2000 == 0: print("scored", k, flush=True)
    print(f"RANK {a.scorer} {a.model} TRAIN {a.in_file}: {metrics(rows, a.field)}", flush=True); sys.exit(0)
for t in a.tests.split(","):
    rows = [json.loads(l) for l in open(f"{D}/test_{t}.jsonl")][: a.n]
    old = metrics(rows, "ce") if all("ce" in r and "gold" in r for r in rows) else "n/a"
    for r in rows:
        r["ce"] = [round(x, 4) for x in score(r["question"], r["docs"])]
    with open(f"{D}/test_{t}_{tag}.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"RANK {a.scorer}{'-' + a.loss if a.scorer == 'minilm' else ' ' + a.model}{'-ft' if a.finetune else ''} {t}: {metrics(rows, 'ce') if all('gold' in r for r in rows) else 'no gold'} | off-the-shelf MiniLM: {old}", flush=True)
