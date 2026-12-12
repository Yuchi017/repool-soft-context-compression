"""Train CompressRAG variants.

stage recon (shared by D, B, C): compressor LoRA + <MEM> embedding + connector learn to reconstruct the
                                 context; decoder frozen (= original backbone). With --init it continues from
                                 a recon checkpoint (e.g. on another domain); output recon_cont_<train file>.
stage qa, --setup:
  raw : no compression, decoder LoRA reads the context as text           (upper bound)
  A   : PISCO-style, no recon stage: compressor + connector + decoder
  D   : recon -> PISCO-style:        compressor + connector + decoder    (--init <recon ckpt>)
  B   : recon -> ICAE-style:         compressor + connector, decoder frozen (--init <recon ckpt>)
  C   : recon -> ours:               decoder only, compressor + connector frozen (--init <recon ckpt>)

Same data, steps and hyper-parameters for every setup. Runs in the `ragtrain` env.
Outputs go to ckpt/<compressor model>_<generator model>/<recon | qa_SETUP> unless --out is given
(compressor and generator share the backbone here, e.g. ckpt/Qwen3.5-4B_Qwen3.5-4B/recon).
usage:
  python scripts/train.py --stage recon --backbone Qwen/Qwen3.5-4B
  python scripts/train.py --stage qa --setup C --init ckpt/Qwen3.5-4B_Qwen3.5-4B/recon/final
"""
import argparse
import json
import math
import os
import random
import sys

import torch
from transformers import Trainer, TrainerCallback, TrainingArguments

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.compress.data import Collator
from src.compress.model import CompressRAG
from src.compress.recon_metrics import entity_hits, recall
from src.compress.recon_metrics import token_f1
from src.metrics import match

# setup -> (compress, train compressor side, train decoder side, starts from the recon checkpoint)
SETUPS = {
    "raw": (False, False, True, False),
    "A": (True, True, True, False),
    "D": (True, True, True, True),
    "B": (True, True, False, True),
    "C": (True, False, True, True),
}


def load_rows(path, n=None, seed=0):
    with open(path) as f:
        rows = [json.loads(l) for l in f]
    if n and n < len(rows):
        random.Random(seed).shuffle(rows)
        rows = rows[:n]
    return rows


class GenerationCheck(TrainerCallback):
    qa_max_new = 32  # --qa_max_new_tokens
    """At every evaluation, generate on fixed val rows and save them to <out>/samples/step-N.jsonl.
    recon: score = token F1 between the rewrite and the context, plus entity recall (spaCy NER);
    qa: score = Match. Same metrics as scripts/recon_eval.py (src/compress/recon_metrics.py)."""

    def __init__(self, model, rows, task, out, loss_log=None, mem_store=None, multi_doc=False, k=None, tag=None, ratio=None,
                 alloc=None):
        """k (pool or nested models): generate with k vectors per passage; samples go to samples_k<k>/, log column
        gen_score_k<k>. tag: a second check set (--gen_check_extra), samples_<tag>[_k<k>]/, column gen_score_<tag>[_k<k>]."""
        self.model, self.rows, self.task, self.loss_log, self.k, self.tag = model, rows, task, loss_log, k, tag
        self.collate = Collator(model, task, for_generation=True, mem_store=mem_store, multi_doc=multi_doc, fixed_ratio=ratio)
        self.ratio, self.alloc = ratio, alloc
        if alloc:  # stage 3 check: residual-allocated vectors at this ratio's budget (samples_<alloc>_r<ratio>/)
            tag = (tag + "_" if tag else "") + alloc
            self.collate_train = Collator(model, task, fixed_ratio=ratio)
        if ratio:  # multi-ratio check: one GenerationCheck per ratio, samples_r<ratio>/, column gen_score_r<ratio>
            tag = (tag + "_" if tag else "") + f"r{ratio}"
            self.tag = tag
        if k:
            self.collate.n_mem = k
        self.name = "_".join(x for x in (tag, f"k{k}" if k else None) if x)
        self.dir = os.path.join(out, f"samples_{self.name}" if self.name else "samples")
        os.makedirs(self.dir, exist_ok=True)

    def on_evaluate(self, args, state, control, **kw):
        self.model.eval()
        preds = []
        for i in range(0, len(self.rows), 8):
            if self.alloc:
                from src.compress.alloc import alloc_generation_inputs
                batch, _ = alloc_generation_inputs(self.model, self.collate_train, self.collate, self.rows[i:i + 8],
                                                   self.ratio, self.alloc)
                batch["ratio_k"] = torch.tensor([self.ratio])
            else:
                batch = {k: v.cuda() for k, v in self.collate(self.rows[i:i + 8]).items()}
            preds += self.model.generate(**batch, max_new_tokens=(600 if getattr(self.model, "ratio", 0) else 200) if self.task == "recon" else self.qa_max_new)
        self.model.train()
        ent = None
        if self.task == "recon":
            scores = [token_f1(p, r["context"]) for p, r in zip(preds, self.rows)]
            ent = recall([h for hs in entity_hits([r["context"] for r in self.rows], preds) for h in hs])
        else:
            scores = [float(match(p, r["answers"])) for p, r in zip(preds, self.rows)]
        self.last_score = sum(scores) / len(scores)
        with open(os.path.join(self.dir, f"step-{state.global_step}.jsonl"), "w") as f:
            for p, r, sc in zip(preds, self.rows, scores):
                f.write(json.dumps({"id": r["id"], "question": r.get("question"), "answers": r.get("answers"),
                                    "context": r["context"], "pred": p, "score": sc}, ensure_ascii=False) + "\n")
        if self.loss_log:
            extra = {"ent_recall": ent} if ent is not None else {}
            extra[f"gen_score_{self.name}" if self.name else "gen_score"] = sum(scores) / len(scores)
            self.loss_log.add(state.global_step, **extra)
        name = "recon token-F1" if self.task == "recon" else "QA Match"
        ent_txt = f"  entity recall: {ent:.3f}" if ent is not None else ""
        name += f" [{self.tag}]" if self.tag else ""
        name += f" k={self.k}" if self.k else ""
        print(f"[step {state.global_step}] {name} on {len(self.rows)} val rows: {sum(scores) / len(scores):.3f}{ent_txt}"
              f"  -> {self.dir}/step-{state.global_step}.jsonl", flush=True)


class LossLog(TrainerCallback):
    """Append every logged value (train loss, eval loss, lr, grad norm) to <out>/train_log.tsv as it happens."""

    COLS = ["step", "loss", "eval_loss", "gen_score", "ent_recall", "learning_rate", "grad_norm",
            "gen_score_k4", "gen_score_k8", "gen_score_k16", "gen_score_k24", "gen_score_k32",
            "gen_score_swap", "gen_score_swap_k8", "gen_score_swap_k24"]

    def __init__(self, out):
        os.makedirs(out, exist_ok=True)
        self.path = os.path.join(out, "train_log.tsv")
        with open(self.path, "w") as f:
            f.write("\t".join(self.COLS) + "\n")

    def add(self, step, **values):
        row = [str(step)] + [f"{values[c]:.6g}" if c in values else "" for c in self.COLS[1:]]
        with open(self.path, "a") as f:
            f.write("\t".join(row) + "\n")

    def on_log(self, args, state, control, logs=None, **kw):
        if logs and ("loss" in logs or "eval_loss" in logs):
            self.add(state.global_step, **{c: logs[c] for c in self.COLS[1:] if c in logs})


class StopAt(TrainerCallback):
    """Stop after a given number of steps while the LR schedule follows --max_steps (to replay a segment of
    an earlier run's schedule)."""

    def __init__(self, step):
        self.step = step

    def on_step_end(self, args, state, control, **kw):
        if self.step and state.global_step >= self.step:
            control.should_training_stop = True


class MixTrainer(Trainer):
    """layer_mix models: the 37-odd layer weights get their own learning rate (--mix_lr, no weight decay); at the
    backbone LR (1e-4) Adam would move each logit by at most ~0.3 over 3k steps, leaving the mix near uniform."""
    mix_lr = 1e-2

    pos_lr = 1e-3
    hint_place = "none"  # recon training with index-time self-check hints (2026-11-20): none / append / inline
    hint_select = "argmax"  # which words become hints (2026-11-24 selector duel); others match argmax's token budget
    hint_budget = "argmax"  # "ratio4": per passage ceil(L/4) - ceil(L/5) tokens = the extra vectors of ratio 4
    sel_lr = 1e-3  # hyco2 selector head
    ll2 = None  # {hint_key: [keep probability per \S+ word]} for hint_select llmlingua2
    alloc = False  # stage 3 (2026-11-26): fixed-ratio loss + residual-allocated loss from one compressor pass
    alloc_random = 0.0  # share of batches with random allocation (main run 100% CE; random = its own run, 1.0)
    alloc_raw = False  # no raw text; a hard token gets its own small chunk instead
    alloc_weighted = False  # chunk mean weighted by the pass-1 CE (+ floor) instead of the plain mean
    alloc_rule = "mass"  # "center": hard tokens (CE > 1 bit) in the middle of small chunks, the rest equal mass
    alloc_signal = "ce"  # "surprisal": chunks of equal raw-text surprisal (decoder without vectors; DAST-style signal)

    def compute_loss(self, model, inputs, return_outputs=False, **kw):
        rows = inputs.pop("_rows", None)
        if self.alloc and rows is not None and model.training:
            loss = self._alloc_loss(model, inputs, rows)
            return (loss, {"loss": loss}) if return_outputs else loss
        if rows is not None and self.hint_place != "none" and model.training:
            inputs = self._with_hints(rows, inputs)
        return super().compute_loss(model, inputs, return_outputs=return_outputs, **kw)

    def prediction_step(self, model, inputs, *a, **kw):  # evaluation: plain reconstruction, no hints
        inputs.pop("_rows", None)
        return super().prediction_step(model, inputs, *a, **kw)

    def _alloc_loss(self, m, inputs, rows):
        """Stage 3: the compressor reads the batch once; (1) fixed-ratio chunks -> reconstruction loss, and its
        teacher-forced residual / argmax errors (detached) -> (2) allocation inside each passage (raw words + chunks
        of equal residual weight, same slot budget, src/compress/alloc.py) -> reconstruction loss from the
        allocated vectors. loss = (1) + (2), so the fixed-ratio reading that the residual comes from stays trained."""
        import random as _r
        from src.compress.alloc import allocate, fixed_spans, residual_from_logits
        rk = round(float(inputs["ratio_k"].flatten()[0]), 4) if "ratio_k" in inputs else m.ratio
        rk = int(rk) if float(rk).is_integer() else rk
        m.ratio = rk
        ids, mask = inputs["comp_ids"], inputs["comp_mask"]
        dev = ids.device
        n_list = mask.sum(1).tolist()
        h = m.encode(ids, mask)
        mem = m.pool_spans(h, ids, mask, fixed_spans(m, ids, mask, rk))
        m._use("decoder")
        out = m.model(inputs_embeds=m.decoder_embeds(inputs["dec_ids"], mem), attention_mask=inputs["dec_mask"],
                      labels=inputs["labels"])
        loss_fixed = out.loss
        rw = residual_from_logits(out.logits.detach(), inputs["labels"], n_list)
        del out
        rng = getattr(self, "_arng", None) or _r.Random(self.args.seed); self._arng = rng
        mode = "random" if self.alloc_random >= 1 or rng.random() < self.alloc_random else \
            ("center" if self.alloc_rule == "center" else "segrand" if self.alloc_rule == "segrand" else "residual")
        sig = None
        if mode in ("residual", "center") and self.alloc_signal == "surprisal":
            from src.compress.alloc import prior_signal
            sig = prior_signal(m, self.data_collator, rows, n_list, dev)
        spans, bgs, nraw, nvec = [], [], 0, 0
        for b, r in enumerate(rows):
            res, wrong = rw[b]
            sp, bg, info = allocate(m.tok, r["context"], n_list[b], rk, sig[b] if sig else res, wrong, mode,
                                    self.alloc_raw, rng)
            spans.append(sp); bgs.append(bg); nraw += info["raw_tokens"]; nvec += info["vectors"]
        new = self.data_collator._decode(rows, {}, bgs)
        wts = None
        if self.alloc_weighted:  # per passage token: pass-1 CE + floor (detached)
            wts = [[x + 0.1 for x in res] for res, _ in rw]
        mem2 = m.pool_spans(h, ids, mask, spans, wts)
        m._use("decoder")
        out2 = m.model(inputs_embeds=m.decoder_embeds(new["dec_ids"].to(dev), mem2),
                       attention_mask=new["dec_mask"].to(dev), labels=new["labels"].to(dev))
        st = getattr(self, "_ast", None) or {"n": 0, "fixed": 0.0, "alloc": 0.0, "raw": 0, "vec": 0, "rows": 0}
        self._ast = st
        st["n"] += 1; st["fixed"] += loss_fixed.item(); st["alloc"] += out2.loss.item()
        st["raw"] += nraw; st["vec"] += nvec; st["rows"] += len(rows)
        if st["rows"] >= 2560:
            print(f"[alloc] step {self.state.global_step}: loss fixed {st['fixed'] / st['n']:.4f} allocated "
                  f"{st['alloc'] / st['n']:.4f} | per passage {st['vec'] / st['rows']:.1f} vectors + "
                  f"{st['raw'] / st['rows']:.1f} raw tokens (last {st['rows']} rows, ratio of last batch {rk})", flush=True)
            self._ast = None
        return loss_fixed + out2.loss

    def _with_hints(self, rows, inputs):
        """Teacher-forced reconstruction from the vectors (no grad) with the current model; words holding a token whose
        argmax is wrong are given as raw text, appended after the vectors or inline after the vector of their chunk
        (same rule as product/selfcheck_hints.py at index time); the decoder input is rebuilt with them."""
        from src.compress.hints import hint_backgrounds, teacher_forced
        m, coll = self.model, self.data_collator
        qa = "rec_ids" in inputs  # QA training with the reconstruction loss (2026-11-23): check on the recon sequences
        tf = (dict(inputs, dec_ids=inputs["rec_ids"], dec_mask=inputs["rec_mask"], labels=inputs["rec_labels"]) if qa
              else inputs)
        pred, lab = teacher_forced(m, tf)
        dev = inputs["dec_ids"].device
        if self.hint_place == "replace":  # ablation: chosen words leave the pooled chunks and stay raw in place
            from src.compress.hints import replace_layout, replace_words, skip_tensor
            ws = replace_words(m, rows, pred, lab)
            lay = [replace_layout(m, r["context"], w) for r, w in zip(rows, ws)]
            bgs, n_hint = [bg for bg, _ in lay], sum(len(w) for w in ws)
            inputs["comp_skip"] = skip_tensor(inputs["comp_ids"], inputs["comp_mask"], [sk for _, sk in lay]).to(dev)
        else:
            res = hint_backgrounds(m, rows, pred, lab, self.hint_place)
            bgs, n_hint = [bg for bg, _ in res], sum(len(w) for _, w in res)
            if self.hint_select != "argmax":
                bgs, n_hint, gates = self._select(rows, tf, res, lab)
        new = coll._decode(rows, {}, bgs)
        inputs.update(dec_ids=new["dec_ids"].to(dev), dec_mask=new["dec_mask"].to(dev), labels=new["labels"].to(dev))
        if qa:  # QA and reconstruction both read vectors + hints
            inputs.update(rec_ids=new["rec_ids"].to(dev), rec_mask=new["rec_mask"].to(dev), rec_labels=new["rec_labels"].to(dev))
        if self.hint_select == "hyco2" and self.hint_place != "replace":
            inputs["dec_gate"] = self._gate_tensor(new["dec_ids"], new["labels"], gates, dev)
        self._hint_words = getattr(self, "_hint_words", 0) + n_hint
        self._hint_rows = getattr(self, "_hint_rows", 0) + len(rows)
        if self._hint_rows >= getattr(self, "_hint_next", 2560):  # ~every 20 steps at 128 rows / step
            print(f"[hints] step {self.state.global_step}: {self._hint_words / self._hint_rows:.2f} words / passage "
                  f"(last {self._hint_rows} rows)", flush=True)
            self._hint_words = self._hint_rows = 0
        return inputs

    def _select(self, rows, tf, res, lab):
        """Selector duel (2026-11-24): hints chosen by another criterion within the argmax hint's token budget
        (per passage). ce = reconstruction CE given the vectors (ours, ranked); surprisal = decoder without vectors
        (LLMLingua-like); llmlingua2 = LLMLingua-2 keep probability; random; hyco2 = learned keep head on the compressor
        states, no direct label, straight-through gates (Gumbel noise for exploration)."""
        import random as _r
        from src.compress.hints import choose_words, hint_key, layout, passage_words, teacher_forced
        m, sel, place = self.model, self.hint_select, self.hint_place
        sep = " " if place == "inline" else "; "
        tokscore = None
        if sel == "ce":
            _, _, lp = teacher_forced(m, tf, with_logp=True)
            tokscore = -lp
        elif sel in ("surprisal", "fragtok"):
            prior = self.data_collator._decode(rows, {}, [""] * len(rows))  # same recon prompt, no vectors
            with torch.no_grad():
                m._use("decoder")
                ids = prior["dec_ids"].to(tf["dec_ids"].device)
                logits = m.model(input_ids=ids, attention_mask=prior["dec_mask"].to(ids.device)).logits[:, :-1].float()
                plab = prior["labels"][:, 1:].to(ids.device)
                lp = torch.log_softmax(logits, -1).gather(2, plab.clamp_min(0)[..., None]).squeeze(-1)
                del logits
            tokscore, lab = -lp.masked_fill(plab == -100, 0.0), plab
        if sel in ("hyco2", "astc"):
            h = m._last_h  # set by the compress() inside teacher_forced (keep_h)
            cmask = tf["comp_mask"]
        rng = getattr(self, "_rng", None) or _r.Random(0); self._rng = rng
        bgs, n_hint, gates = [], 0, []
        for b, (r, (_, aw)) in enumerate(zip(rows, res)):
            ctx = r["context"]
            if self.hint_budget == "ratio4":
                n_ctx = min(len(m.tok(ctx, add_special_tokens=False).input_ids), 512)
                budget = -(-n_ctx // 4) - (-(-n_ctx // 5))
            else:
                budget = len(m.tok(sep.join(aw), add_special_tokens=False).input_ids) if aw else 0
            W = passage_words(m, ctx)
            g = {}
            if budget == 0:
                words = []
            elif tokscore is not None:
                pos = (lab[b] != -100).nonzero().squeeze(1)
                ts = tokscore[b, pos].tolist()
                mx = lambda w: max(ts[i] for i in w[3] if i < len(ts)) if any(i < len(ts) for i in w[3]) else -1e9
                if sel == "fragtok":  # multi-token words first (tokens per word), surprisal breaks ties
                    words = choose_words(m, W, lambda w: (len(w[3]), mx(w)), budget, sep)
                else:
                    words = choose_words(m, W, mx, budget, sep)
            elif sel == "astc":  # ASTC-like: exact values (digits / underscores) first, then pooled-state merge error
                import re as _re
                ids_c = m.tok(ctx, add_special_tokens=False).input_ids[:512]
                hb = h[b][cmask[b].bool()][-len(ids_c):].float()
                err = torch.cat([(c - c.mean(0)).norm(dim=-1) / c.norm(dim=-1).clamp_min(1e-6)
                                 for c in torch.split(hb, m.row_chunks(ids_c))]).tolist()
                me = lambda w: max(err[i] for i in w[3] if i < len(err)) if any(i < len(err) for i in w[3]) else -1e9
                words = choose_words(m, W, lambda w: (bool(_re.search(r"[\d_]", w[0])), me(w)), budget, sep)
            elif sel == "llmlingua2":
                import re as _re
                ps = self.ll2.get(hint_key(ctx))
                starts = {mt.start(): p for mt, p in zip(_re.finditer(r"\S+", ctx), ps or [])}
                words = choose_words(m, W, lambda w: starts.get(w[1], 0.0), budget, sep)
            elif sel == "random":
                rs = {w[1]: rng.random() for w in W}
                words = choose_words(m, W, lambda w: rs[w[1]], budget, sep)
            elif sel == "hyco2":
                hb = h[b][cmask[b].bool()][-len(m.tok(ctx, add_special_tokens=False).input_ids[:4096]):]
                logit = m.selector(hb.float()).squeeze(-1)  # per passage token, with grad
                lmax = {w[1]: torch.stack([logit[i] for i in w[3] if i < len(logit)]).max() for w in W
                        if any(i < len(logit) for i in w[3])}
                noisy = {k: v.item() - math.log(-math.log(rng.random() + 1e-9) + 1e-9) for k, v in lmax.items()}
                words = choose_words(m, [w for w in W if w[1] in noisy], lambda w: noisy[w[1]], budget, sep)
                starts = {w[0]: w[1] for w in W}
                g = {w: torch.sigmoid(lmax[starts[w]]) for w, _ in words if starts.get(w) in lmax}
            else:
                raise ValueError(sel)
            bgs.append(layout(m, ctx, words, place)); n_hint += len(words); gates.append(g)
        return bgs, n_hint, gates

    def _gate_tensor(self, dec_ids, labels, gates, dev):
        """[batch, seq] gates: 1 everywhere; on the tokens of each kept word, 1 + s - sg(s) (forward value 1)."""
        gate = torch.ones(dec_ids.shape, device=dev)
        for b, g in enumerate(gates):
            if not g:
                continue
            row = dec_ids[b].tolist()
            lab_start = next((i for i, v in enumerate(labels[b].tolist()) if v != -100), len(row))
            cur = 0
            for w, s in g.items():
                pat = self.model.tok(" " + w, add_special_tokens=False).input_ids
                for i in range(cur, lab_start - len(pat) + 1):
                    if row[i:i + len(pat)] == pat:
                        for j in range(i, i + len(pat)):
                            gate[b, j] = gate[b, j] + (s - s.detach())
                        cur = i + len(pat)
                        break
        return gate

    def create_optimizer(self):
        """Own groups (no weight decay): layer-mix weights at mix_lr, pool_pos weights at pos_lr (2026-11-18)."""
        groups = []
        if getattr(self.model, "layer_mix", False):
            groups.append((list(self.model.mixer.parameters()), self.mix_lr))
        if getattr(self.model, "pool_pos", False):
            groups.append(([self.model.pos_w], self.pos_lr))
        if getattr(self.model, "router_on", False):  # 11-30
            groups.append(([self.model.r_q.weight, self.model.r_k.weight], self.pos_lr))
        if getattr(self.model, "pool_anchor", False):  # 11-30
            groups.append(([self.model.anchor.weight], self.pos_lr))
        if getattr(self.model, "pool_attn", 0):  # 11-28: zero-init pooling weights need their own, larger lr
            groups.append(([self.model.pa_pos, self.model.pa_u], self.pos_lr))
        if getattr(self.model, "selector", None) is not None:
            groups.append((list(self.model.selector.parameters()), self.sel_lr))
        if not groups or self.optimizer is not None:
            return super().create_optimizer()
        flags = [[p.requires_grad for p in ps] for ps, _ in groups]
        for ps, _ in groups:
            for p in ps:
                p.requires_grad = False
        opt = super().create_optimizer()
        for (ps, lr), fl in zip(groups, flags):
            for p, f in zip(ps, fl):
                p.requires_grad = f
            if any(fl):
                opt.add_param_group({"params": ps, "lr": lr, "weight_decay": 0.0})
        return opt


class RowsCollator(Collator):
    """Collator that also passes the raw rows (for the hint pass in MixTrainer._with_hints)."""

    def __call__(self, rows):
        b = super().__call__(rows)
        b["_rows"] = rows
        return b


class PlateauStop(TrainerCallback):
    """Early stopping on the first generation check (2026-11-16, product/): keep the best checkpoint in <out>/best
    (score > best + delta); stop after `patience` evaluations in a row without such a gain. Must come after the
    GenerationCheck it reads in the callback list. Also logs the layer weights of layer_mix models."""

    def __init__(self, model, check, out, patience, delta, min_steps=0, min_score=0.0):
        self.model, self.check, self.out, self.patience, self.delta = model, check, out, patience, delta
        self.min_steps, self.min_score = min_steps, min_score
        self.best, self.bad = -1.0, 0

    def on_evaluate(self, args, state, control, **kw):
        if getattr(self.model, "layer_mix", False):
            w = self.model.mixer.weights()
            with open(os.path.join(self.out, "layer_weights.jsonl"), "a") as f:
                f.write(json.dumps({"step": state.global_step, "gamma": self.model.mixer.gamma.item(),
                                    "w": [round(x, 5) for x in w]}) + "\n")
            top = sorted(range(len(w)), key=lambda i: -w[i])[:5]
            print(f"[step {state.global_step}] layer weights top-5: " + ", ".join(f"h{i} {w[i]:.3f}" for i in top),
                  flush=True)
        if not self.patience:
            return
        cs = self.check if isinstance(self.check, list) else [self.check]  # multi-ratio: mean over the ratio checks
        score = sum(c.last_score for c in cs) / len(cs)
        if score > self.best + self.delta:
            self.best, self.bad = score, 0
            if state.global_step > 0:
                self.model.save(os.path.join(self.out, "best"))
                with open(os.path.join(self.out, "best", "best.json"), "w") as f:
                    json.dump({"step": state.global_step, "score": score}, f)
        else:
            self.bad += 1
        print(f"[step {state.global_step}] plateau check: score {score:.3f}, best {self.best:.3f}, "
              f"{self.bad}/{self.patience} without +{self.delta}", flush=True)
        if self.bad >= self.patience and state.global_step >= self.min_steps and self.best >= self.min_score:
            print(f"[step {state.global_step}] stopping: no gain for {self.patience} evaluations", flush=True)
            control.should_training_stop = True


class SaveEvery(TrainerCallback):
    def __init__(self, model, out, every, start=0):
        self.model, self.out, self.every, self.start = model, out, every, start

    def on_step_end(self, args, state, control, **kw):
        if self.every and state.global_step % self.every == 0 and state.global_step >= self.start:
            self.model.save(os.path.join(self.out, f"step-{state.global_step}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["recon", "qa"])
    ap.add_argument("--setup", choices=list(SETUPS), help="qa stage only")
    ap.add_argument("--init", default=None, help="recon checkpoint (setups D, B, C)")
    ap.add_argument("--backbone", default="unsloth/Llama-3.1-8B-Instruct")
    ap.add_argument("--n_mem", type=int, default=8, help="<MEM> vectors per passage (new models only; --init keeps its own)")
    ap.add_argument("--train", default=os.path.join(ROOT, "data/processed/pisco_qca_train.jsonl"))
    ap.add_argument("--val", default=os.path.join(ROOT, "data/processed/pisco_qca_val.jsonl"))
    ap.add_argument("--n_train", type=int, default=None, help="subsample the training set")
    ap.add_argument("--n_val", type=int, default=500)
    ap.add_argument("--out", default=None, help="default: ckpt/<compressor>_<generator>/<recon | qa_SETUP>")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max_steps", type=int, default=-1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=16)
    ap.add_argument("--save_steps", type=int, default=0)
    ap.add_argument("--eval_steps", type=int, default=130, help="~30 min at batch 8 x accum 16 on one L40S")
    ap.add_argument("--warmup", type=float, default=0.05, help="warmup steps (float = ratio of total steps)")
    ap.add_argument("--stop_at", type=int, default=None, help="stop after this many steps (schedule uses --max_steps)")
    ap.add_argument("--n_key_mem", type=int, default=0,
                    help="recon: reserve the last k <MEM> vectors for the passage's digit strings (+ auxiliary loss)")
    ap.add_argument("--entity_weight", type=float, default=1.0,
                    help="recon: loss weight of tokens inside named entities (spaCy), 1 = plain mean")
    ap.add_argument("--mem_dir", default=None,
                    help="qa: read precomputed (refined) vectors from <mem_dir>/{train,val} (scripts/refine_dump.py) "
                         "instead of running the compressor")
    ap.add_argument("--answers", default=None,
                    help="qa: jsonl of {id, target} (scripts/qa_teacher.py) -> train on these answers (distillation) "
                         "instead of the gold answer; must cover every train and val row")
    ap.add_argument("--recon_train", choices=["compressor", "decoder", "both"], default="compressor",
                    help="recon stage: which side learns (default: compressor + connector, generator frozen)")
    ap.add_argument("--recon_weight", type=float, default=0.0,
                    help="qa: + this x the loss of rewriting the passage from the same vectors (keeps the decoder able "
                         "to reconstruct), 0 = plain QA training")
    ap.add_argument("--multi_doc", action="store_true",
                    help="qa: rows with \"contexts\" are read whole (k passages, each compressed on its own; src.compress.data.Collator)")
    ap.add_argument("--pool", action="store_true",
                    help="new models only: mean-pooling compressor (src/compress/model.py, pool=True) instead of <MEM> tokens")
    ap.add_argument("--pool_ks", default=None,
                    help="pool models: comma-separated numbers of vectors per passage, one drawn per batch (e.g. 4,8,16,24,32)")
    ap.add_argument("--router", action="store_true", help="ratio pooling: H-Net-style learned boundaries, fixed budget (11-30)")
    ap.add_argument("--pool_anchor", action="store_true", help="ratio pooling: vector = mean + A h_first (zero-init, 11-30)")
    ap.add_argument("--pool_lookahead", type=int, default=0, help="ratio pooling: chunk j also averages the next N states (11-30)")
    ap.add_argument("--bidir", nargs="?", const="full", default=False, choices=["full", "prefix", "block"],
                    help="new models only: non-causal compressor attention; full (default when given) or prefix "
                         "(passage bidirectional, <MEM> sees everything; CompressRAG docstring)")
    ap.add_argument("--gen_check_n", type=int, default=32, help="val rows generated at every evaluation")
    ap.add_argument("--ratio", type=int, default=0,
                    help="new pool models only: ceil(passage tokens / ratio) vectors per passage, passages up to 512 tokens "
                         "(CompressRAG docstring); 0 = fixed --n_mem")
    ap.add_argument("--pool_pos", action="store_true",
                    help="ratio models: order-aware pooling, per-position weights inside a chunk (CompressRAG docstring); "
                         "with --init from a mean-pool checkpoint it starts as the plain mean")
    ap.add_argument("--hint_place", default="none", choices=["none", "append", "inline", "replace"],
                    help="recon training with self-check hints: argmax-wrong words of the current model as raw text")
    ap.add_argument("--hint_select", default="argmax",
                    choices=["argmax", "ce", "surprisal", "llmlingua2", "random", "hyco2", "fragtok", "astc"],
                    help="selector duel: words chosen by this criterion within the argmax hint's token budget")
    ap.add_argument("--ratio_ks", default=None, help="multi-ratio training, e.g. 5,10,15: one ratio per batch (ratio models)")
    ap.add_argument("--gen_check_ratios", default=None,
                    help="validation recon at each of these ratios (e.g. 5,10,15); the plateau rule uses their mean")
    ap.add_argument("--alloc", action="store_true",
                    help="stage 3: fixed-ratio loss + residual-allocated loss (src/compress/alloc.py), ratio models")
    ap.add_argument("--alloc_random", type=float, default=0.0, help="share of batches with random allocation (1 = random run)")
    ap.add_argument("--alloc_raw", action="store_true", help="ablation: argmax-wrong words as raw text (default: vectors only)")
    ap.add_argument("--alloc_weighted", action="store_true", help="chunk mean weighted by the pass-1 CE (+ floor)")
    ap.add_argument("--alloc_rule", default="mass", choices=["mass", "center", "segrand"],
                    help="center: hard tokens in the middle of small chunks (chunk-end dilution in causal pooling)")
    ap.add_argument("--alloc_signal", default="ce", choices=["ce", "surprisal"],
                    help="what the chunks equalise: reconstruction CE given the vectors, or raw-text surprisal")
    ap.add_argument("--ratio_range", default=None,
                    help="stage 3: continuous ratio per batch, log-uniform in LO,HI (e.g. 4,16); replaces --ratio_ks")
    ap.add_argument("--len_emb", type=int, default=0, help="ratio models: chunk-length embedding up to this length")
    ap.add_argument("--pool_attn", type=int, default=0, help="learned position/content pooling weights inside chunks")
    ap.add_argument("--qa_spans", default="", help="QA training: comma-separated tto_boundaries.py dumps; matching passages use these chunks")
    ap.add_argument("--qa_segrand", action="store_true", help="QA training: segment-random chunk sizes in compress() (same budget)")
    ap.add_argument("--hint_budget", default="argmax", choices=["argmax", "ratio4"],
                    help="token budget of non-argmax selectors: argmax hint string, or the extra vectors of ratio 4")
    ap.add_argument("--ll2_scores", default=os.path.join(ROOT, "results/llmlingua2_scores.jsonl"))
    ap.add_argument("--hint_store", default=None,
                    help="jsonl from product/hint_dump.py: precomputed self-check hints next to the vectors (ratio models)")
    ap.add_argument("--frag", type=int, default=0,
                    help="ratio models: words of >= FRAG tokens get chunks of their own (CompressRAG docstring)")
    ap.add_argument("--pos_lr", type=float, default=1e-3, help="pool_pos: learning rate of the position weights")
    ap.add_argument("--qa_max_new_tokens", type=int, default=32,
                    help="qa generation check: answer length (mixed-source data has summaries)")
    ap.add_argument("--comp_layers", type=int, default=0, help="12-09: compressor uses only the first N layers (0 = all)")
    ap.add_argument("--layer_mix", action="store_true",
                    help="new pool models only: pool a learned scalar mix of all hidden-state layers (CompressRAG docstring)")
    ap.add_argument("--patience", type=int, default=0,
                    help="stop after this many evaluations without a gain of --min_delta in the (first) generation "
                         "check; the best checkpoint is kept in <out>/best. 0 = off")
    ap.add_argument("--min_delta", type=float, default=0.005)
    ap.add_argument("--save_from", type=int, default=0, help="--save_steps checkpoints only from this step on")
    ap.add_argument("--min_steps", type=int, default=0, help="no plateau stop before this step")
    ap.add_argument("--min_score", type=float, default=0.0,
                    help="no plateau stop before the best check score reaches this (e.g. past the recon 'jump')")
    ap.add_argument("--mix_lr", type=float, default=1e-2, help="layer_mix: learning rate of the layer weights")
    ap.add_argument("--gen_check_ks", default=None,
                    help="pool or nested models: comma-separated k values for the generation check (nested: first k vectors)")
    ap.add_argument("--gen_check_extra", default=None,
                    help="PATH:N:TAG - also generate on the last N rows of PATH at every evaluation (e.g. substituted "
                         "passages, to see whether the reader reads the vectors or answers from memory); column gen_score_<TAG>")
    ap.add_argument("--nested_weights", default=None,
                    help="nested training: comma-separated loss weights, one per k of --nested_ks in increasing k order "
                         "(normalized to sum 1); default: token mean over all rows")
    ap.add_argument("--nested_ks", default=None,
                    help="causal <MEM> models: comma-separated prefix sizes, e.g. 4,8,12,16,20,24 (max = n_mem); every passage "
                         "is compressed once and the loss is the mean over k of the loss with its first k vectors (Matryoshka)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data_seed", type=int, default=None,
                    help="seed of the train / val subsample (default: --seed); fix it to vary only init and data order")
    args = ap.parse_args()

    if args.stage == "recon":  # --init optional: continue reconstruction training
        compress = True
        train_c, train_d = {"compressor": (True, False), "decoder": (False, True), "both": (True, True)}[args.recon_train]
    else:
        assert args.setup, "--setup is required for the qa stage"
        compress, train_c, train_d, needs_init = SETUPS[args.setup]
        assert bool(args.init) == needs_init, f"--init is {'required' if needs_init else 'not used'} here"

    key = dict(n_key_mem=args.n_key_mem) if args.n_key_mem else {}
    if args.init and args.ratio:  # continue a fixed-k pool model as a ratio model (product exp 4)
        key["ratio"] = args.ratio
    if args.init and args.pool_pos:
        key["pool_pos"] = True
    if args.init and args.router:
        key["router"] = True
    if args.init and args.pool_anchor:
        key["pool_anchor"] = True
    if args.init and args.frag:
        key["frag"] = args.frag
    if args.len_emb:
        key["len_emb"] = args.len_emb
    if args.pool_attn:
        key["pool_attn"] = args.pool_attn
    if args.comp_layers:  # 12-09 light compressor (first N layers)
        key["comp_layers"] = args.comp_layers
    model = (CompressRAG.load(args.init, **key) if args.init
             else CompressRAG(args.backbone, compress=compress, n_mem=args.n_mem, pool=args.pool, bidir=args.bidir, pool_lookahead=args.pool_lookahead, pool_anchor=args.pool_anchor, router=args.router,
                              layer_mix=args.layer_mix, ratio=args.ratio, pool_pos=args.pool_pos, frag=args.frag, **key))
    if args.qa_segrand:
        model.seg_random = True
    if args.qa_spans:  # {(ratio, key): chunk sizes} from tto_boundaries.py --dump (with key) on the training passages
        model.span_table = {}
        for path in args.qa_spans.split(","):
            for o in map(json.loads, open(path)):
                model.span_table[(o["ratio"], o["key"])] = [b - a for a, b in o["spans"]]
        print(f"qa_spans: {len(model.span_table)} precomputed chunkings", flush=True)
    GenerationCheck.qa_max_new = args.qa_max_new_tokens
    pool_ks = [int(k) for k in args.pool_ks.split(",")] if args.pool_ks else None
    assert not pool_ks or model.pool or (not model.bidir and max(pool_ks) <= model.n_mem)  # 12-01: causal <MEM>, one k per batch
    nested_ks = [int(k) for k in args.nested_ks.split(",")] if args.nested_ks else None
    assert not (nested_ks and pool_ks)
    if args.nested_weights:
        w = [float(x) for x in args.nested_weights.split(",")]
        assert nested_ks and len(w) == len(nested_ks)
        model.nest_weights = {k: x / sum(w) for k, x in zip(sorted(nested_ks), w)}
        print(f"nested loss weights: {model.nest_weights}")
    if args.out is None:
        name = model.cfg["backbone"].split("/")[-1]
        if args.stage == "qa":
            tag = f"qa_{args.setup}"
        else:
            data = os.path.basename(args.train).split(".")[0].replace("_train", "")
            tag = f"recon_cont_{data}" if args.init else "recon" if args.n_mem == 8 else f"recon_mem{args.n_mem}"
        args.out = os.path.join(ROOT, "ckpt", f"{name}_{name}", tag)
    if args.recon_weight:
        assert args.stage == "qa" and model.compress_ctx and not model.n_key_mem
        model.recon_weight = args.recon_weight
    model.set_trainable(compressor=train_c, decoder=train_d)
    model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.cuda()
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"stage={args.stage} setup={args.setup} compress={compress} train compressor={train_c} decoder={train_d} "
          f"trainable params={n_train / 1e6:.1f}M")

    task = "recon" if args.stage == "recon" else "qa"
    data_seed = args.seed if args.data_seed is None else args.data_seed
    val_rows = load_rows(args.val, args.n_val, data_seed)
    train_rows = load_rows(args.train, args.n_train, data_seed)
    if args.answers:
        assert args.stage == "qa"
        with open(args.answers) as f:
            targets = {r["id"]: r["target"] for r in map(json.loads, f)}
        for r in train_rows + val_rows:
            r["target"] = targets[r["id"]]
        print(f"distillation targets from {args.answers} ({len(targets)} answers)")
    mem_store = None
    if args.mem_dir:  # one store for train + val rows: the Trainer uses the same collator for both
        assert args.stage == "qa" and not train_c, "precomputed vectors only make sense with a frozen compressor"
        from refine_dump import load_mem
        train_mem, val_mem = (load_mem(os.path.join(args.mem_dir, s)) for s in ("train", "val"))
        assert not train_mem.keys() & val_mem.keys()
        mem_store = {**train_mem, **val_mem}
        print(f"precomputed vectors: {len(train_mem)} train, {len(val_mem)} val from {args.mem_dir}")
    loss_log = LossLog(args.out)
    extra_checks = []
    if args.gen_check_extra:
        import ast
        path, n, tag = args.gen_check_extra.split(":")
        with open(path) as f:
            rows = [json.loads(l) for l in f][-int(n):]
        for r in rows:  # some files store the alias list as its Python repr
            if isinstance(r["answers"], str):
                r["answers"] = ast.literal_eval(r["answers"])
        extra_checks = [GenerationCheck(model, rows, task, args.out, loss_log, mem_store, args.multi_doc, k, tag)
                        for k in ([int(x) for x in args.gen_check_ks.split(",")] if args.gen_check_ks else [None])]
    if args.gen_check_ratios:
        checks = [GenerationCheck(model, val_rows[:args.gen_check_n], task, args.out, loss_log, mem_store, args.multi_doc,
                                  ratio=int(r)) for r in args.gen_check_ratios.split(",")]
        if args.alloc:  # the allocated reading at the same budgets (the plateau rule averages all checks)
            checks += [GenerationCheck(model, val_rows[:args.gen_check_n], task, args.out, loss_log, mem_store,
                                       args.multi_doc, ratio=int(r), alloc="surprisal" if args.alloc_signal == "surprisal" else ("center" if args.alloc_rule == "center" else "residual"))
                       for r in args.gen_check_ratios.split(",")]
    else:
        checks = [GenerationCheck(model, val_rows[:args.gen_check_n], task, args.out, loss_log, mem_store, args.multi_doc, k)
                  for k in ([int(x) for x in args.gen_check_ks.split(",")] if args.gen_check_ks else [None])]
    MixTrainer.mix_lr, MixTrainer.pos_lr = args.mix_lr, args.pos_lr
    MixTrainer.hint_place = args.hint_place
    MixTrainer.hint_select = args.hint_select
    MixTrainer.hint_budget = args.hint_budget
    assert args.hint_select == "argmax" or args.hint_place in ("inline", "append")
    if args.hint_select == "hyco2":
        model.add_selector()
    if args.hint_select == "astc":
        model.keep_h = True  # pooled states for the merge error
    if args.hint_select == "llmlingua2":
        from src.compress.hints import hint_key as _hk
        MixTrainer.ll2 = {d["key"]: d["p"] for d in map(json.loads, open(args.ll2_scores))}
    if args.hint_store:
        from src.compress.data import Collator as _C
        from src.compress.hints import load_hint_store
        assert getattr(model, "ratio", 0) and args.hint_place == "none"
        _C.hint_bg = load_hint_store(args.hint_store)
        print(f"hint store {args.hint_store}: {len(_C.hint_bg)} passages", flush=True)
    assert args.hint_place == "none" or (getattr(model, "ratio", 0) and (task == "recon" or args.recon_weight > 0)), \
        "hints: ratio models, recon training or QA with the reconstruction loss (the check runs on its recon sequences)"
    assert args.hint_place != "replace" or task == "recon"
    MixTrainer.alloc, MixTrainer.alloc_random, MixTrainer.alloc_raw = args.alloc, args.alloc_random, args.alloc_raw
    MixTrainer.alloc_weighted, MixTrainer.alloc_signal = args.alloc_weighted, args.alloc_signal
    MixTrainer.alloc_rule = args.alloc_rule
    assert not args.alloc or (getattr(model, "ratio", 0) and task == "recon" and args.hint_place == "none")
    CollCls = RowsCollator if args.hint_place != "none" or args.alloc else Collator
    trainer = MixTrainer(
        model=model,
        args=TrainingArguments(
            output_dir=args.out, num_train_epochs=args.epochs, max_steps=args.max_steps,
            per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum, learning_rate=args.lr, warmup_steps=args.warmup,
            weight_decay=0.1, max_grad_norm=1.0, bf16=True, logging_steps=10, eval_strategy="steps",
            eval_steps=args.eval_steps, eval_on_start=True, save_strategy="no", report_to="tensorboard", remove_unused_columns=False,
            dataloader_num_workers=2, seed=args.seed),
        train_dataset=train_rows,
        eval_dataset=val_rows,
        data_collator=CollCls(model, task, entity_weight=args.entity_weight, mem_store=mem_store, multi_doc=args.multi_doc, ks=pool_ks,
                               recon_aux=args.recon_weight > 0, nested_ks=nested_ks,
                               ratio_ks=[int(r) for r in args.ratio_ks.split(",")] if args.ratio_ks else None,
                               ratio_range=[float(r) for r in args.ratio_range.split(",")] if args.ratio_range else None),
        callbacks=[SaveEvery(model, args.out, args.save_steps, args.save_from), loss_log, *checks, *extra_checks,
                   PlateauStop(model, checks if args.gen_check_ratios else checks[0], args.out, args.patience, args.min_delta,
                               args.min_steps, args.min_score), StopAt(args.stop_at)],
    )
    trainer.train()
    print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    model.save(os.path.join(args.out, "final"))
    with open(os.path.join(args.out, "final", "train_args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)


if __name__ == "__main__":
    main()
