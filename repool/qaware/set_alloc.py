"""Set-aware allocation (2026-12-02, ).
Independent scoring (MiniLM question x passage, then softmax) cannot see what the OTHER passages say: duplicates both get
budget, a second-hop passage looks irrelevant on its own. SetAllocator reads the whole pool at once, from PRECOMPUTED
passage representations (4 mean-pooled chunks of the compressor states per passage, query-agnostic, stored offline) plus
the question (one compressor pass, ~20 tokens) and the independent MiniLM score as a feature; 2 transformer layers
(dim 512) over [question; K x 4 tokens] -> per-passage CORRECTION delta (zero-init head: starts exactly at the current
method); final score = z(MiniLM) + delta. Query-time cost: ~1 + 4K tokens through 2 small layers (< 1 ms).
Supervision: HotpotQA train supporting facts (listwise: -mean over gold passages of log softmax(score)).
  --extract : features for N train questions + the 500 test questions (ours_ce compressor, MiniLM scores)
  --train   : train SetAllocator; report weaker-gold rank / top-2 and write data/qaware/test_hotpot_set.jsonl (ce = new scores)
usage: python product/qaware/set_alloc.py --extract --ckpt <ours_ce/final> [--n_train 15000]
       python product/qaware/set_alloc.py --train"""
import argparse, json, os, random, sys
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from src.compress.data import _pad

FEAT = "data/qaware/set_feats"


def zs(x):
    return (x - x.mean(-1, keepdim=True)) / (x.std(-1, unbiased=False, keepdim=True) + 1e-6)


def extract(a):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from src.compress.model import CompressRAG
    os.makedirs(FEAT, exist_ok=True)
    m = CompressRAG.load(a.ckpt).cuda().eval(); tok = m.tok
    ctok = AutoTokenizer.from_pretrained("cross-encoder/ms-marco-MiniLM-L6-v2")
    ce = AutoModelForSequenceClassification.from_pretrained("cross-encoder/ms-marco-MiniLM-L6-v2").cuda().eval().half()
    ids = lambda t, n=128: tok(t, add_special_tokens=False).input_ids[:n] or tok("?", add_special_tokens=False).input_ids

    @torch.no_grad()
    def feats(q, docs):
        ctx = [ids(d) for d in docs]
        x = _pad(ctx, tok.pad_token_id, "left").cuda(); mk = _pad([[1] * len(c) for c in ctx], 0, "left").cuda()
        h = m.encode(x, mk); out = []
        for i in range(len(docs)):
            hi = h[i][mk[i].bool()].float(); out.append(torch.stack([c.mean(0) for c in torch.tensor_split(hi, min(4, hi.shape[0]))] +
                                                                    [hi.mean(0)] * (4 - min(4, hi.shape[0]))))
        qi = torch.tensor([ids(q, 64)], device="cuda"); hq = m.encode(qi, torch.ones_like(qi))[0].float().mean(0)
        b = ctok([q] * len(docs), docs, truncation=True, max_length=256, padding=True, return_tensors="pt").to("cuda")
        s = ce(**b).logits.squeeze(-1).float()
        return torch.stack(out).half().cpu(), hq.half().cpu(), s.cpu()

    def pack(df, n, name):
        recs = []
        for k in range(min(n, len(df))):
            r = df.iloc[k]; c = r["context"]; sup = set(r["supporting_facts"]["title"])
            docs = [f"{t}. {''.join(s)}" for t, s in zip(c["title"], c["sentences"])]
            gold = torch.tensor([t in sup for t in c["title"]])
            if gold.sum() < 1:
                continue
            f, q, s = feats(r["question"], docs)
            recs.append({"id": r["id"], "type": r["type"], "f": f, "q": q, "ce": s, "gold": gold})
            if k % 2000 == 0:
                print(name, k, flush=True)
        torch.save(recs, f"{FEAT}/{name}.pt")
    if a.data:  # 12-03: any jsonl with question / docs / gold / ce (e.g. data/qaware/qgc/train_shuf.jsonl), no MiniLM rerun
        import itertools
        recs = []
        for k, l in enumerate(itertools.islice(open(a.data), a.n_train)):
            r = json.loads(l); f, q, _ = feats(r["question"], r["docs"])
            recs.append({"id": r["id"], "type": r.get("type", r.get("source", "")), "f": f, "q": q, "ce": torch.tensor(r["ce"]), "gold": torch.tensor(r["gold"])})
            if k % 2000 == 0:
                print(a.name, k, flush=True)
        torch.save(recs, f"{FEAT}/{a.name}.pt"); return
    tr = pd.concat([pd.read_parquet(f"data/qaware/hotpot/distractor/train-0000{i}-of-00002.parquet") for i in (0, 1)], ignore_index=True)
    tr = tr.sample(frac=1.0, random_state=0).reset_index(drop=True)
    pack(tr, a.n_train, "train")
    va = pd.read_parquet("data/qaware/hotpot/distractor/validation-00000-of-00001.parquet")
    pack(va, 500, "test")  # = the first 500 rows of data/qaware/test_hotpot.jsonl


class SetAllocator(nn.Module):
    def __init__(self, D, dim=512, layers=2, heads=8, kmax=20):
        super().__init__()
        self.inp = nn.Linear(D, dim); self.qtag = nn.Parameter(torch.zeros(dim)); self.doc = nn.Embedding(kmax, dim)
        self.sfeat = nn.Linear(1, dim)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout=0.1, batch_first=True, norm_first=True), layers)
        self.head = nn.Linear(dim, 1); nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)

    def forward(self, f, q, s):
        """f [B, K, 4, D], q [B, D], s [B, K] (z-scored independent scores) -> final scores [B, K]"""
        B, K, C, _ = f.shape
        x = self.inp(f) + self.doc.weight[:K][None, :, None] + (0 if getattr(self, "no_ce", False) else self.sfeat(s[..., None])[:, :, None])
        x = torch.cat([(self.inp(q) + self.qtag)[:, None], x.reshape(B, K * C, -1)], 1)
        mask = None
        if getattr(self, "independent", False):  # ablation: each passage sees only itself + the question (no competitors)
            g = torch.cat([torch.full((1,), -1, device=x.device), torch.arange(K, device=x.device).repeat_interleave(C)])
            allow = (g[:, None] == g[None, :]) | (g[None, :] == -1)
            mask = torch.zeros(allow.shape, device=x.device).masked_fill(~allow, float("-inf"))
        y = self.enc(x, mask=mask)[:, 1:].reshape(B, K, C, -1).mean(2)
        if getattr(self, "no_ce", False):  # no reranker at all: the score comes from the network alone
            return self.head(y).squeeze(-1)
        return s + self.head(y).squeeze(-1)


def batchify(recs, idx):
    K = max(recs[i]["f"].shape[0] for i in idx)
    f = torch.zeros(len(idx), K, 4, recs[idx[0]]["f"].shape[-1]); q = torch.stack([recs[i]["q"] for i in idx]).float()
    s = torch.full((len(idx), K), -1e4); g = torch.zeros(len(idx), K); mask = torch.zeros(len(idx), K, dtype=torch.bool)
    for j, i in enumerate(idx):
        r = recs[i]; k = r["f"].shape[0]; f[j, :k] = r["f"].float(); s[j, :k] = zs(r["ce"]); g[j, :k] = r["gold"].float(); mask[j, :k] = True
    return f.cuda(), q.cuda(), s.cuda(), g.cuda(), mask.cuda()


def ranks(scores, gold):
    order = sorted(range(len(scores)), key=lambda i: -scores[i]); rk = {i: k for k, i in enumerate(order)}
    return sorted(rk[i] for i, x in enumerate(gold) if x)


def train(a):
    tr = torch.load(f"{FEAT}/train.pt"); te = torch.load(f"{FEAT}/test.pt"); D = tr[0]["f"].shape[-1]
    net = SetAllocator(D).cuda(); net.independent = a.independent; net.no_ce = a.no_ce
    if a.no_ce:  # the head must start non-zero, there is no score to correct
        nn.init.normal_(net.head.weight, std=0.02)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01); rng = random.Random(0)

    def evaluate():
        net.eval(); out = {}
        with torch.no_grad():
            for i in range(0, len(te), 64):
                idx = list(range(i, min(i + 64, len(te)))); f, q, s, g, mk = batchify(te, idx); sc = net(f, q, s)
                for j, k in enumerate(idx):
                    out[k] = sc[j][mk[j]].tolist()
        net.train(); res = {}
        for name, get in (("independent", lambda k: te[k]["ce"].tolist()), ("set-aware", lambda k: out[k])):
            for t in ("bridge", "comparison"):
                rr = [ranks(get(k), te[k]["gold"].tolist()) for k in range(len(te)) if te[k]["type"] == t]
                rr = [r for r in rr if len(r) == 2]
                res[(name, t)] = (sum(r[1] <= 1 for r in rr) / len(rr), sum(r[1] >= 5 for r in rr) / len(rr))
        return res, out
    for ep in range(a.epochs):
        idx = list(range(len(tr))); rng.shuffle(idx); tot = 0.0
        for i in range(0, len(idx), a.bs):
            f, q, s, g, mk = batchify(tr, idx[i:i + a.bs]); sc = net(f, q, s).masked_fill(~mk, -1e4)
            loss = -(F.log_softmax(sc, -1) * g).sum(-1).div(g.sum(-1)).mean()
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        res, out = evaluate()
        print(f"epoch {ep}: train loss {tot / (len(idx) / a.bs):.3f} | " + " | ".join(
            f"{n} {t}: weaker gold top-2 {v[0]:.0%} outside top-5 {v[1]:.0%}" for (n, t), v in res.items()), flush=True)
    tag = ("indep" if a.independent else "set") + ("_noce" if a.no_ce else "")
    torch.save(net.state_dict(), f"{FEAT}/set_alloc_{tag}.pt")
    rows = [json.loads(l) for l in open("data/qaware/test_hotpot.jsonl")][:len(te)]
    with open(f"data/qaware/test_hotpot_{tag}.jsonl", "w") as fo:
        for k, r in enumerate(rows):
            assert r["id"] == te[k]["id"]
            fo.write(json.dumps(dict(r, ce=[round(x, 4) for x in out[k]])) + "\n")
    print(f"wrote data/qaware/test_hotpot_{tag}.jsonl", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", action="store_true"); ap.add_argument("--train", action="store_true"); ap.add_argument("--ckpt", default="")
    ap.add_argument("--n_train", type=int, default=15000); ap.add_argument("--epochs", type=int, default=6); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--independent", action="store_true"); ap.add_argument("--data", default=""); ap.add_argument("--name", default="train"); ap.add_argument("--no_ce", action="store_true")
    a = ap.parse_args()
    extract(a) if a.extract else train(a)
