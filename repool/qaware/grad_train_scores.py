"""12-05: gradient-norm teacher on TRAIN rows. For each row: uniform r16 compression, loss of the GOLD short answer, gradient w.r.t. each passage's vectors,
score = normalised gradient norm per passage -> field dast_g (kept next to gold / ce / dast_a). Resumable (appends; skips ids already written).
usage: python product/qaware/grad_train_scores.py --ckpt <plain reader> --train_in data/qaware/qgc/train_shuf_dast.jsonl --train_out data/qaware/qgc/train_shuf_grad.jsonl"""
import argparse, json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_md as T
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--train_in", required=True); ap.add_argument("--train_out", required=True); ap.add_argument("--n", type=int, default=0); ap.add_argument("--target", default="gold", choices=["gold", "teacher", "own"], help="gold = gold short answer; teacher = the uncompressed LLM's answer sentence (row target; no labels); own = the reader's own answer under uniform compression (no labels)"); ap.add_argument("--field", default="dast_g")
a = ap.parse_args(); T.STORE = "r1"; T.M_PER = 8; T.LEN_BUDGET = True
md = T.MD("ours", a.ckpt); m = md.m; m.eval(); md.kmax = 64
for p in m.parameters():
    p.requires_grad_(False)
done = {json.loads(l)["id"] for l in open(a.train_out)} if os.path.exists(a.train_out) else set()
rows = [json.loads(l) for l in open(a.train_in)]; rows = rows[: a.n] if a.n else rows; t0 = time.time(); k = 0
with open(a.train_out, "a") as f:
    for i, r in enumerate(rows):
        if r["id"] in done: continue
        with torch.no_grad():
            mem, ks, _ = md.mems(r, "uniform")
        if a.target == "own":
            with torch.no_grad():
                dg = md.dec_batch([r], [ks], gen=True); m._use("decoder")
                o = m.model.generate(inputs_embeds=m.decoder_embeds(dg["dec_ids"], mem), attention_mask=dg["dec_mask"], max_new_tokens=48, do_sample=False, pad_token_id=md.tok.pad_token_id)
                tg = md.tok.decode(o[0], skip_special_tokens=True).strip() or "unknown"; r["own_answer"] = tg
        else:
            tg = r["answers"][0] if a.target == "gold" else r["target"]
        v = mem.detach().clone().requires_grad_(True); d = md.dec_batch([dict(r, target=tg)], [ks], gen=False); m._use("decoder")
        loss = m.model(inputs_embeds=m.decoder_embeds(d["dec_ids"], v), attention_mask=d["dec_mask"], labels=d["labels"]).loss
        g, = torch.autograd.grad(loss, v); s = [float(x.sum()) for x in g.float().norm(dim=-1).split(ks)]; tot = sum(s) or 1.0
        r[a.field] = [round(x / tot, 5) for x in s]; f.write(json.dumps(r) + "\n"); k += 1
        if k % 500 == 0: f.flush(); print(f"GRADTRAIN {i} / {len(rows)}  {(time.time() - t0) / k:.2f} s/row", flush=True)
print("GRADTRAIN done", len(rows), flush=True)
