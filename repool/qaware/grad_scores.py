"""12-05: gradient-norm allocation scores on TEST rows (follow-up of grad_diag: the gradient norm of the answer loss w.r.t. a passage's vectors finds the gold
passage much more often than the reader attention: NQ .64 vs .41, HQA .90 vs .75, TQA .86-.89 vs .80 on train rows).
  gself : target = the reader's OWN answer generated under uniform compression (no labels; deployable but costs a generation + a backward pass)
  ggold : target = the gold short answer (reference only, uses the label)
Writes test_<t>_gself.jsonl / test_<t>_ggold.jsonl with dast_a := normalised gradient norm per passage (so train_md's dastq_a mode allocates with it)."""
import argparse, json, os, sys, statistics as st
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_md as T
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--tests", default="nq_shuf,tqa_shuf,hqa_shuf"); ap.add_argument("--n", type=int, default=300); ap.add_argument("--dir", default="data/qaware/qgc"); ap.add_argument("--view", type=int, default=8, help="vectors per 128 tokens of the SCORING view: 8 = r16, 4 = r32, 2 = r64"); ap.add_argument("--gen_tok", type=int, default=48); ap.add_argument("--tag", default=""); ap.add_argument("--no_gold", action="store_true")
a = ap.parse_args(); T.STORE = "r1"; T.M_PER = a.view; T.LEN_BUDGET = True
md = T.MD("ours", a.ckpt); m = md.m; m.eval(); md.kmax = 64
for p in m.parameters():
    p.requires_grad_(False)


def gnorm(r, mem, ks, target):
    v = mem.detach().clone().requires_grad_(True); d = md.dec_batch([dict(r, target=target)], [ks], gen=False); m._use("decoder")
    loss = m.model(inputs_embeds=m.decoder_embeds(d["dec_ids"], v), attention_mask=d["dec_mask"], labels=d["labels"]).loss
    g, = torch.autograd.grad(loss, v); s = [float(x.sum()) for x in g.float().norm(dim=-1).split(ks)]; tot = sum(s) or 1.0
    return [round(x / tot, 5) for x in s]


for t in a.tests.split(","):
    rows = [json.loads(l) for l in open(f"{a.dir}/test_{t}.jsonl")][: a.n]; O = {"gself": [], "ggold": []}; top = {"gself": [], "ggold": []}
    for i, r in enumerate(rows):
        r.setdefault("ce", [0.0] * len(r["docs"]))
        with torch.no_grad():
            mem, ks, _ = md.mems(r, "uniform"); d = md.dec_batch([r], [ks], gen=True); m._use("decoder")
            out = m.model.generate(inputs_embeds=m.decoder_embeds(d["dec_ids"], mem), attention_mask=d["dec_mask"], max_new_tokens=a.gen_tok, do_sample=False, pad_token_id=md.tok.pad_token_id)
            own = md.tok.decode(out[0], skip_special_tokens=True).strip() or "unknown"
        for k, tg in ((("gself", own),) if a.no_gold else (("gself", own), ("ggold", r["answers"][0]))):
            s = gnorm(r, mem, ks, tg); O[k].append(dict(r, dast_a=s, dast_p=[0.0] * len(s), dast_actx=[0.0] * len(s)))
            if any(r.get("gold") or []):
                top[k].append(float(bool(r["gold"][max(range(len(s)), key=lambda j: s[j])])))
        if i % 100 == 0: print(t, i, flush=True)
    for k in O:
        if not O[k]: continue
        with open(f"{a.dir}/test_{t}_{k}{a.tag}.jsonl", "w") as f:
            f.writelines(json.dumps(x) + "\n" for x in O[k])
    print(f"GRADSCORE {t}: top passage is gold: own-answer gradient {st.mean(top['gself'] or [0]):.3f} | gold-answer gradient {st.mean(top['ggold'] or [0]):.3f} (n {len(top['gself'])}) view {a.view} gen_tok {a.gen_tok}", flush=True)
