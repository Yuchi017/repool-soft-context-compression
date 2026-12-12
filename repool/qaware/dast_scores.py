"""DAST-style allocation scores on OUR reader (2026-12-04, compare with DAST, Chen et al., ACL Findings 2025, arXiv 2502.11493).
DAST gives each chunk a number of soft tokens from two signals of the LLM itself (their Eq. 3-5):
  local  P_i = summed negative log-likelihood of chunk i read ALONE (lower = "more relevant")
  global A_i = attention from "the last token vector" to chunk i's compressed tokens, summed
  S_i = alpha * A_i - (1 - alpha) * P_i / sum_k P_k   (alpha = .5), softmax, d_i = M * S_i (+ a re-allocation step on a rate set).
Not specified in the paper: layers / heads of the attention, whether the last token is after the question, the softmax placement, the
rate set. Here, on our plain reader with a uniform ratio-16 compression of every passage (chunk = passage):
  dast_p    : P_i (base LM, no adapter, passage alone, summed bits)
  dast_a    : A_i from the LAST prompt token (after the question -> query-aware reading), mean over layers and heads, normalised over passages
  dast_actx : A_i from the first token after the last vector (sees only the context -> query-agnostic reading)
Writes data/qaware/qgc/test_<t>_dast.jsonl (first --n rows + the three fields). The combination / allocation is done in train_md.py (--modes).
usage: python product/qaware/dast_scores.py --ckpt <plain reader> [--tests nq_shuf,tqa_shuf,hqa_shuf] [--n 300]"""
import argparse, json, math, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_md as T


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--tests", default="nq_shuf,tqa_shuf,hqa_shuf"); ap.add_argument("--n", type=int, default=300)
    # 12-04: --train_out = score a random sample of --n TRAINING rows (attention only, no P) for distilling the attention into the allocator
    # 12-04 (is the 22M allocator too small?) --layers 2,4,8,14: also write test_<t>_dastL<n>.jsonl whose dast_a uses only the FIRST n decoder
    # layers (= what a scorer made of the first n layers of the decoder could see; its cost scales with n / 28)
    ap.add_argument("--layers", default=""); ap.add_argument("--arch", default="ours"); ap.add_argument("--m_max", type=int, default=64); ap.add_argument("--tag", default="dast"); ap.add_argument("--dir", default="data/qaware/qgc"); ap.add_argument("--no_p", action="store_true"); ap.add_argument("--view", type=int, default=8, help="vectors per 128 tokens of the scoring view (8 = r16, 32 = r4, 2 = r64)")
    ap.add_argument("--train_in", default="data/qaware/qgc/train_shuf.jsonl"); ap.add_argument("--train_out", default=""); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); T.STORE = "r1"; T.M_PER = a.view; T.LEN_BUDGET = True
    T.M_MAX = a.m_max; md = T.MD(a.arch, a.ckpt); m, tok = md.m, md.tok; m.eval(); md.kmax = 64 if a.arch == "ours" else a.m_max
    try:
        m.model.set_attn_implementation("eager")
    except Exception as e:
        print("set_attn_implementation failed:", e, flush=True)
    import random
    for t in (["TRAIN"] if a.train_out else a.tests.split(",")):
        if a.train_out:
            rows = [json.loads(l) for l in open(a.train_in)]; random.Random(a.seed).shuffle(rows); rows = rows[: a.n]
        else:
            rows = [json.loads(l) for l in open(f"{a.dir}/test_{t}.jsonl")][: a.n]
        out = []; LY = [int(x) for x in a.layers.split(",") if x]; outL = {n: [] for n in LY}
        for qi, r in enumerate(rows):
            with torch.no_grad():
                r.setdefault("ce", [0.0] * len(r["docs"]))  # task files have no reranker scores; the plain-reader path reads the field
                mem, ks, _ = md.mems(r, "uniform")
                d = md.dec_batch([r], [ks], gen=True); m._use("decoder")
                o = m.model(inputs_embeds=m.decoder_embeds(d["dec_ids"], mem), attention_mask=d["dec_mask"], output_attentions=True)
                attL = torch.stack([x[0].float().mean(0) for x in o.attentions])  # [layers, T, T], mean over heads
                att = attL.mean(0)
                pos = (d["dec_ids"][0] == m.mem_id).nonzero().squeeze(1); assert len(pos) == sum(ks), (len(pos), sum(ks))
                last, ctx_end = att.shape[0] - 1, int(pos[-1]) + 1
                A, Actx, s0 = [], [], 0
                for k in ks:
                    p = pos[s0:s0 + k]; s0 += k
                    A.append(float(att[last, p].sum())); Actx.append(float(att[ctx_end, p].sum()))
                m._use("decoder"); P = []
                with m.model.disable_adapter():
                    for doc in ([] if (a.train_out or a.no_p) else r["docs"]):
                        c = md.ids(doc); x = torch.tensor([[tok.bos_token_id] + c]).cuda()
                        lp = torch.log_softmax(m.model(input_ids=x).logits[0, :-1].float(), -1).gather(1, x[0, 1:, None]).squeeze(1)
                        P.append(float(-lp.sum() / math.log(2)))
            if len(P) != len(ks):
                P = [0.0] * len(ks)  # --no_p / training rows: attention only
            nz = lambda v: [x / (sum(v) or 1.0) for x in v]
            for n in LY:
                an = attL[:n].mean(0); s1 = 0; An = []
                for k in ks:
                    An.append(float(an[last, pos[s1:s1 + k]].sum())); s1 += k
                outL[n].append(dict(r, dast_p=[0.0] * len(ks), dast_a=[round(x, 5) for x in nz(An)], dast_actx=[0.0] * len(ks)))
            out.append(dict(r, dast_p=[round(x, 2) for x in P], dast_a=[round(x, 5) for x in nz(A)], dast_actx=[round(x, 5) for x in nz(Actx)]))
            if qi % (1000 if a.train_out else 50) == 0:
                g = [bool(x) for x in r.get("gold") or [False] * len(ks)]; print(t, qi, "attention share on gold (query-aware / context-only): %.2f / %.2f, uniform would be %.2f" % (
                    sum(x for x, y in zip(out[-1]["dast_a"], g) if y), sum(x for x, y in zip(out[-1]["dast_actx"], g) if y), sum(g) / len(g)), flush=True)
        with open(a.train_out or f"{a.dir}/test_{t}_{a.tag}.jsonl", "w") as f:
            f.writelines(json.dumps(x) + "\n" for x in out)
        print(f"wrote test_{t}_dast.jsonl ({len(out)} rows)", flush=True)
        for n in LY:
            with open(f"data/qaware/qgc/test_{t}_dastL{n}.jsonl", "w") as f:
                f.writelines(json.dumps(x) + "\n" for x in outL[n])


if __name__ == "__main__":
    main()
