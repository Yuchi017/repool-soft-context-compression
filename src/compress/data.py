"""Batches for CompressRAG.

Data rows: {"question", "context", "answers"} (e.g. data/processed/pisco_qca_*.jsonl).

  recon : compressor reads the context; decoder (chat format) is asked to repeat it from the <MEM> vectors.
          A text instruction is used instead of a learned <AE> token, so a frozen decoder stays fully frozen.
  qa    : decoder answers the question from the background (the <MEM> vectors, or the raw context when the
          model does not compress). Target = the gold answer as written in the context (alias lists, e.g.
          TriviaQA / Freebase, are unordered and can start with odd variants such as misspellings).
Loss only on the assistant reply; recon training can up-weight the tokens of named entities (entity_weight).
"""
import torch
import torch.nn.functional as F

from src.compress.model import MEM
from src.compress.recon_metrics import CODE, entity_spans
from src.metrics import contains

SYSTEM = ("You are a helpful assistant. Your task is to extract relevant information from provided documents "
          "and to answer to questions as briefly as possible.")
RECON_INSTRUCTION = "Repeat the text above exactly."
# token ids (not a dict); no "thinking" block for models that have one (Qwen3.x), ignored by others (Llama)
TEMPLATE_KW = dict(tokenize=True, return_dict=False, enable_thinking=False)
KEY_PREFIX = "Key numbers:"   # models with reserved key-number vectors (n_key_mem > 0)
KEY_INSTRUCTION = "List the key numbers above."
MAX_KEY_TOKENS = 48
MAX_CONTEXT_TOKENS = int(__import__("os").environ.get("MEM_CTX_TOK", 160))  # 12-08: env MEM_CTX_TOK (Qwen3-4B second backbone: 256 >= the same text in Qwen tokens, max 240). contexts were cut to fit the compressors' 128-token window; this is only a guard
MAX_CONTEXT_TOKENS_RATIO = 512  # ratio models (product/, 2026-11-17): mixed-source passages up to 512 tokens


def target_answer(row):
    """row["target"] if given (distillation: the uncompressed generator's answer, scripts/qa_teacher.py),
    else the first gold answer that appears in the context (every row has one), else the first one."""
    if row.get("target") is not None:
        return row["target"]
    return next((a for a in row["answers"] if contains(row["context"], a)), row["answers"][0])


def messages(task, row, background):
    if task == "recon":
        return [{"role": "user", "content": f"{background}\n\n{RECON_INSTRUCTION}"},
                {"role": "assistant", "content": row["context"]}]
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Background:\n{background}\n\nQuestion: {row['question']}"},
            {"role": "assistant", "content": target_answer(row)}]


def _as_list(x):
    import ast
    return ast.literal_eval(x) if isinstance(x, str) and x.startswith("[") else list(x)


def _pad(seqs, value, side):
    n = max(len(s) for s in seqs)
    pads = [[value] * (n - len(s)) for s in seqs]
    return torch.tensor([p + s if side == "left" else s + p for s, p in zip(seqs, pads)])


def key_numbers(context):
    """The passage's digit strings (numbers, dates, IDs, codes) in order of appearance, without repeats."""
    seen = dict.fromkeys(m.group(0) for m in CODE.finditer(context))
    return "; ".join(seen) if seen else "none"


def entity_token_weights(tok, context, weight):
    """Per-token loss weights of the context: `weight` for tokens overlapping an entity (entity_spans), else 1."""
    spans = [(s, e) for s, e, _ in entity_spans(context)]
    offsets = tok(context, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    return [weight if any(a < e and s < b for s, e in spans) else 1.0 for a, b in offsets]


class Collator:
    hint_bg = None  # {hint_key(context): background} (src/compress/hints.py): precomputed self-check hints, ratio models

    def __init__(self, model, task: str, for_generation: bool = False, entity_weight: float = 1.0, mem_store=None,
                 recon_aux: bool = False, multi_doc: bool = False, ks=None, nested_ks=None, ratio_ks=None,
                 fixed_ratio=None, ratio_range=None):
        """entity_weight != 1 (recon training only): adds "weights", the per-token loss weights of the targets.
        mem_store ({row id: [n_mem, hidden] tensor}, scripts/refine_dump.load_mem): adds "mem", precomputed vectors
        used instead of the compressor (no compressor inputs then).
        recon_aux (qa training only): adds "rec_*", the reconstruction sequence of each row's passage from the same
        vectors, so that QA training keeps the decoder able to rewrite the passage."""
        assert task in ("recon", "qa")
        self.tok, self.task, self.gen = model.tok, task, for_generation
        self.compress, self.n_mem, self.mem_id = model.compress_ctx, model.n_mem, model.mem_id
        self.n_key = getattr(model, "n_key_mem", 0)
        self.entity_weight = entity_weight if task == "recon" and not for_generation else 1.0
        self.mem_store = mem_store
        self.recon_aux = recon_aux and task == "qa" and not for_generation
        # multi_doc (qa only, opt-in): rows with "contexts" (a list of k passages, e.g. PISCO's top-5 retrieval) are
        # read whole: each passage is compressed on its own, the reader sees k blocks of n_mem <MEM> tokens separated by
        # newlines (uncompressed: the k texts separated by newlines). Off by default, since some test files carry a
        # "contexts" field for other uses.
        self.multi_doc = multi_doc and task == "qa"
        # pool models (model.pool): the compressor reads the passage alone (no <MEM> tokens appended). ks (training
        # only): each batch uses k vectors per passage, k drawn from ks with a seed taken from the batch's row ids,
        # so a given batch (train or val) always gets the same k; the model reads k from the placeholders.
        self.pool = getattr(model, "pool", False)
        # ratio models: row i gets len(model.row_chunks(ids_i)) placeholders, passages up to 512 tokens
        self.ratio = getattr(model, "ratio", 0)
        self.max_ctx = MAX_CONTEXT_TOKENS_RATIO if self.ratio else MAX_CONTEXT_TOKENS
        self.row_chunks = model.row_chunks if self.ratio else None
        # multi-ratio (2026-11-24): ratio_ks = training, one ratio per batch drawn with a seed from the row ids;
        # fixed_ratio = one ratio (validation checks). The batch carries "ratio_k" so the model chunks the same way
        # (the Collator may run in a DataLoader worker, so it cannot set the model's ratio itself).
        self.ratio_ks, self.fixed_ratio = (list(ratio_ks) if ratio_ks else None), fixed_ratio
        self.ratio_range = tuple(ratio_range) if ratio_range else None
        assert not (self.ratio_ks or fixed_ratio or self.ratio_range) or self.ratio
        assert not self.ratio or not (ks or nested_ks or self.multi_doc or self.n_key)  # recon_aux: ok (2026-11-23)
        self.ks = list(ks) if ks else None
        # 12-01: also causal <MEM> models (prefix k of n_mem, one k per batch = the MEM analogue of ratio_ks)
        assert not self.ks or ((self.pool or not getattr(model, "bidir", False)) and not for_generation)
        # nested_ks (training only, causal <MEM> models with n_mem = max(nested_ks)): each passage is compressed once
        # into n_mem vectors and its decoder sequence is repeated once per k in nested_ks with k placeholders; the
        # model gives row j the first nest_k[j] vectors of passage nest_src[j] (CompressRAG.forward).
        self.nested_ks = sorted(nested_ks) if nested_ks else None
        if self.nested_ks:
            assert self.compress and not self.pool and not getattr(model, "bidir", False) and not self.n_key
            assert max(self.nested_ks) == self.n_mem and not for_generation and not self.multi_doc
            assert mem_store is None and not self.recon_aux and self.entity_weight == 1.0

    def __call__(self, rows):
        tok, batch = self.tok, {}
        if self.nested_ks:
            ids = lambda t: tok(t, add_special_tokens=False).input_ids
            ctx = [ids(r["context"])[:MAX_CONTEXT_TOKENS] + [self.mem_id] * self.n_mem for r in rows]
            batch["comp_ids"] = _pad(ctx, tok.pad_token_id, "left")
            batch["comp_mask"] = _pad([[1] * len(c) for c in ctx], 0, "left")
            parts = [self._decode(rows, {}, [MEM * k] * len(rows)) for k in self.nested_ks]
            n = max(p["dec_ids"].size(1) for p in parts)
            for key, pad in (("dec_ids", tok.pad_token_id), ("dec_mask", 0), ("labels", -100)):
                batch[key] = torch.cat([F.pad(p[key], (0, n - p[key].size(1)), value=pad) for p in parts])
            batch["nest_src"] = torch.arange(len(rows)).repeat(len(self.nested_ks))
            batch["nest_k"] = torch.tensor(self.nested_ks).repeat_interleave(len(rows))
            return batch
        if self.ks:
            import random, zlib
            self.n_mem = random.Random(zlib.crc32("|".join(str(r.get("id", r.get("question"))) for r in rows).encode())).choice(self.ks)
        n_app = 0 if self.pool else self.n_mem  # <MEM> tokens appended to the compressor input
        if self.multi_doc:
            docs = [_as_list(r["contexts"]) if "contexts" in r else [r["context"]] for r in rows]
            if self.compress:
                assert not self.n_key and self.mem_store is None
                ids = lambda t: tok(t, add_special_tokens=False).input_ids
                ctx = [ids(c)[:MAX_CONTEXT_TOKENS] + [self.mem_id] * n_app for d in docs for c in d]
                batch["comp_ids"] = _pad(ctx, tok.pad_token_id, "left")
                batch["comp_mask"] = _pad([[1] * len(c) for c in ctx], 0, "left")
            return self._decode(rows, batch, ["\n".join([MEM * self.n_mem] * len(d)) if self.compress else "\n".join(d)
                                              for d in docs])
        if self.ratio and self.compress:
            ids = lambda t: tok(t, add_special_tokens=False).input_ids
            ctx = [ids(r["context"])[:self.max_ctx] for r in rows]
            rk = self.fixed_ratio
            if self.ratio_ks:
                import random, zlib
                rk = random.Random(zlib.crc32("|".join(str(r.get("id", r.get("question", r["context"][:40]))) for r in rows).encode())).choice(self.ratio_ks)
            elif self.ratio_range:  # stage 3 (2026-11-26): continuous ratio, log-uniform in [lo, hi], 2 decimals
                import math, random, zlib
                g = random.Random(zlib.crc32("|".join(str(r.get("id", r.get("question", r["context"][:40]))) for r in rows).encode()))
                lo, hi = self.ratio_range
                rk = round(math.exp(g.uniform(math.log(lo), math.log(hi))), 2)
            if rk:
                batch["ratio_k"] = torch.tensor([rk])
            if self.mem_store is not None:
                batch["mem"] = torch.cat([self.mem_store[r["id"]] for r in rows])
            else:
                batch["comp_ids"] = _pad(ctx, tok.pad_token_id, "left")
                batch["comp_mask"] = _pad([[1] * len(c) for c in ctx], 0, "left")
            bgs = [MEM * len(self.row_chunks(c, rk)) for c in ctx]
            if Collator.hint_bg is not None:
                from src.compress.hints import hint_key
                hb = [Collator.hint_bg.get(hint_key(r["context"])) for r in rows]
                assert all(h is None or h.count(MEM) == bg.count(MEM) for h, bg in zip(hb, bgs)), "hint store: k mismatch"
                bgs = [h or bg for h, bg in zip(hb, bgs)]
            return self._decode(rows, batch, bgs)
        if self.compress and self.mem_store is not None:
            batch["mem"] = torch.stack([self.mem_store[r["id"]] for r in rows])
        elif self.compress:
            ids = lambda t: tok(t, add_special_tokens=False).input_ids
            if self.n_key:  # [passage] MEM x (n - k)  "Key numbers: ..."  MEM x k
                ctx = [ids(r["context"])[:MAX_CONTEXT_TOKENS] + [self.mem_id] * (self.n_mem - self.n_key)
                       + ids(f"\n{KEY_PREFIX} {key_numbers(r['context'])}")[:MAX_KEY_TOKENS] + [self.mem_id] * self.n_key
                       for r in rows]
            else:
                ctx = [ids(r["context"])[:MAX_CONTEXT_TOKENS] + [self.mem_id] * n_app for r in rows]
            batch["comp_ids"] = _pad(ctx, tok.pad_token_id, "left")
            batch["comp_mask"] = _pad([[1] * len(c) for c in ctx], 0, "left")

        background = (MEM * (self.n_mem - self.n_key) + f"\n{KEY_PREFIX} " + MEM * self.n_key if self.n_key
                      else MEM * self.n_mem)
        return self._decode(rows, batch, [background if self.compress else r["context"] for r in rows])

    def _decode(self, rows, batch, backgrounds):
        tok = self.tok
        background = backgrounds[0]
        dec, labels, weights = [], [], []
        for r, bg in zip(rows, backgrounds):
            msgs = messages(self.task, r, bg)
            prompt = tok.apply_chat_template(msgs[:-1], add_generation_prompt=True, **TEMPLATE_KW)
            if self.gen:
                dec.append(prompt)
                continue
            full = tok.apply_chat_template(msgs, **TEMPLATE_KW)
            assert full[:len(prompt)] == prompt
            dec.append(full)
            labels.append([-100] * len(prompt) + full[len(prompt):])
            if self.entity_weight != 1.0:
                w = entity_token_weights(tok, r["context"], self.entity_weight)
                assert full[len(prompt):len(prompt) + len(w)] == tok(r["context"], add_special_tokens=False).input_ids
                weights.append([0.0] * len(prompt) + w + [1.0] * (len(full) - len(prompt) - len(w)))

        side = "left" if self.gen else "right"
        batch["dec_ids"] = _pad(dec, tok.pad_token_id, side)
        batch["dec_mask"] = _pad([[1] * len(d) for d in dec], 0, side)
        if not self.gen:
            batch["labels"] = _pad(labels, -100, side)
        if weights:
            batch["weights"] = _pad(weights, 0.0, side)
        if self.n_key and self.task == "recon" and not self.gen:  # auxiliary: list the key numbers from their vectors
            aux, aux_labels = [], []
            for r in rows:
                msgs = [{"role": "user", "content": f"{KEY_PREFIX} {MEM * self.n_key}\n\n{KEY_INSTRUCTION}"},
                        {"role": "assistant", "content": key_numbers(r["context"])}]
                prompt = tok.apply_chat_template(msgs[:-1], add_generation_prompt=True, **TEMPLATE_KW)
                full = tok.apply_chat_template(msgs, **TEMPLATE_KW)
                aux.append(full)
                aux_labels.append([-100] * len(prompt) + full[len(prompt):])
            batch["aux_ids"] = _pad(aux, tok.pad_token_id, "right")
            batch["aux_mask"] = _pad([[1] * len(a) for a in aux], 0, "right")
            batch["aux_labels"] = _pad(aux_labels, -100, "right")
        if self.recon_aux:
            rec, rec_labels = [], []
            for r, bg in zip(rows, backgrounds):  # per-row background (ratio models: k_i vectors + hints)
                msgs = messages("recon", r, bg)
                prompt = tok.apply_chat_template(msgs[:-1], add_generation_prompt=True, **TEMPLATE_KW)
                full = tok.apply_chat_template(msgs, **TEMPLATE_KW)
                rec.append(full)
                rec_labels.append([-100] * len(prompt) + full[len(prompt):])
            batch["rec_ids"] = _pad(rec, tok.pad_token_id, "right")
            batch["rec_mask"] = _pad([[1] * len(x) for x in rec], 0, "right")
            batch["rec_labels"] = _pad(rec_labels, -100, "right")
        return batch
