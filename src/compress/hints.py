"""Index-time self-check hints (product/, 2026-11-20/22): words of the passage that the compressor's own
teacher-forced reconstruction gets wrong (a token with a wrong argmax) are kept as raw text next to the vectors.

Placements: "append" = MEM x k + "\nExact strings: a; b" ; "inline" = each word after the <MEM> of its chunk.
Used by scripts/train.py (online hints during recon training), product/hint_dump.py (precomputed hint store for QA
training / evaluation) and read back by src/compress/data.Collator (hint store).
"""
import hashlib, json

import torch

from src.compress.data import MAX_CONTEXT_TOKENS_RATIO
from src.compress.model import MEM


def hint_key(context):
    return hashlib.sha1(context.encode()).hexdigest()


def word_span(ctx, a, b):
    """(start, end) of the whitespace word holding token span [a, b), skipping the token's leading whitespace
    (Qwen byte-level tokens carry the space before a word: ' album' starts at the space). None for pure whitespace.
    Fix 2026-11-22: the old rule ctx.rfind(" ", 0, a) took the previous word too ("new album")."""
    while a < b and ctx[a].isspace():
        a += 1
    if a >= b:
        return None
    s, e = a, a  # the word ends at the first whitespace after the token's first character
    while s > 0 and not ctx[s - 1].isspace():
        s -= 1
    while e < len(ctx) and not ctx[e].isspace():
        e += 1
    return s, e


def teacher_forced(m, inputs, with_logp=False):
    """(argmax predictions, labels) of the reconstruction from the vectors, shifted to align; with_logp: also
    log p(label) per position (0 where unlabelled), for the CE-ranked selector."""
    with torch.no_grad():
        m._pool_k(inputs["dec_ids"], inputs.get("comp_ids"))
        mem = m.compress(inputs["comp_ids"], inputs["comp_mask"])
        m._use("decoder")
        logits = m.model(inputs_embeds=m.decoder_embeds(inputs["dec_ids"], mem), attention_mask=inputs["dec_mask"]).logits
        pred, lab = logits[:, :-1].argmax(-1), inputs["labels"][:, 1:]
        if with_logp:
            lp = torch.log_softmax(logits[:, :-1].float(), -1).gather(2, lab.clamp_min(0)[..., None]).squeeze(-1)
            lp = lp.masked_fill(lab == -100, 0.0)
        del logits
    return (pred, lab, lp) if with_logp else (pred, lab)


def layout(m, ctx, words, place):
    """Background string for one passage: words = [(word, index of its last token)]."""
    enc = m.tok(ctx, add_special_tokens=False)
    ids = enc.input_ids[:MAX_CONTEXT_TOKENS_RATIO]
    chunks = m.row_chunks(ids)
    k = len(chunks)
    if not words or place == "none":
        return MEM * k
    if place == "append":
        return MEM * k + "\nExact strings: " + "; ".join(w for w, _ in words)
    ends, acc = [], 0
    for z in chunks:
        acc += z; ends.append(acc)
    slot = [[] for _ in range(k)]
    for w, last in words:
        slot[next((i for i, x in enumerate(ends) if last < x), k - 1)].append(w)
    return "".join(MEM + ((" " + " ".join(sl) + " ") if sl else "") for sl in slot)


def passage_words(m, ctx):
    """Whitespace words inside the compressor window: [(word, start, end, token indices)] and the offsets."""
    import re
    enc = m.tok(ctx, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc.input_ids[:MAX_CONTEXT_TOKENS_RATIO]
    offs = enc.offset_mapping[:len(ids)]
    W = []
    for mt in re.finditer(r"\S+", ctx):
        idx = [j for j, (x, y) in enumerate(offs) if x < mt.end() and y > mt.start()]
        if idx:
            W.append((mt.group(), mt.start(), mt.end(), idx))
    return W


def choose_words(m, W, score, budget, sep=" "):
    """Greedy: words by descending score while the joined hint string stays within `budget` tokens.
    score(word tuple) -> float. Returns [(word, last token index)] in passage order (first occurrence)."""
    out, seen = [], set()
    for w in sorted(W, key=score, reverse=True):
        if w[0] in seen:
            continue
        if len(m.tok(sep.join([x[0] for x in out] + [w[0]]), add_special_tokens=False).input_ids) > budget:
            continue
        seen.add(w[0]); out.append(w)
    out.sort(key=lambda w: w[1])
    return [(w[0], max(w[3])) for w in out]


def hint_backgrounds(m, rows, pred, lab, place):
    """Per row: (background string, list of hint words). Same rule as the online hint pass of the recon training."""
    tok, out = m.tok, []
    for b, r in enumerate(rows):
        ctx = r["context"]
        enc = tok(ctx, add_special_tokens=False, return_offsets_mapping=True)
        ids = enc.input_ids[:MAX_CONTEXT_TOKENS_RATIO]
        offs = enc.offset_mapping[:len(ids)]
        chunks = m.row_chunks(ids)
        k = len(chunks)
        pos = (lab[b] != -100).nonzero().squeeze(1)[:len(ids)]
        wrong = (pred[b, pos] != lab[b, pos]).nonzero().squeeze(1).tolist()
        words, seen = [], set()
        for i in wrong:
            sp = word_span(ctx, *offs[i])
            if sp is None:
                continue
            s0, e = sp
            w = ctx[s0:e]
            if w not in seen:
                seen.add(w)
                words.append((w, max(j for j, (x, y) in enumerate(offs) if x < e and y > s0)))
        if not words or place == "none":
            bg = MEM * k
        elif place == "append":
            bg = MEM * k + "\nExact strings: " + "; ".join(w for w, _ in words)
        else:
            ends, acc = [], 0
            for z in chunks:
                acc += z; ends.append(acc)
            slot = [[] for _ in range(k)]
            for w, last in words:
                slot[next((i for i, x in enumerate(ends) if last < x), k - 1)].append(w)
            bg = "".join(MEM + ((" " + " ".join(sl) + " ") if sl else "") for sl in slot)
        out.append((bg, [w for w, _ in words]))
    return out


def replace_layout(m, ctx, words):
    """"replace" hints (2026-11-23, ablation vs adding): the chosen words are NOT pooled; they stay raw text at their
    own place and the vectors come from the remaining tokens (ceil(L_rest / ratio) chunks).
    words: [(word, start char, end char)] -> (background, skipped token indices within the compressor window).
    Order: each word sits after the vector of the last chunk that ends before it."""
    enc = m.tok(ctx, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc.input_ids[:MAX_CONTEXT_TOKENS_RATIO]
    offs = enc.offset_mapping[:len(ids)]
    skip, first = set(), []
    for w, s0, e in words:
        idx = [j for j, (x, y) in enumerate(offs) if x < e and y > s0]
        if idx:
            skip.update(idx); first.append((min(idx), w))
    rest = [j for j in range(len(ids)) if j not in skip]
    if not rest:  # keep at least one pooled token
        rest = [0]; skip.discard(0)
    events, pos = [], 0
    for size in m.row_chunks(rest):
        events.append((rest[pos + size - 1], 1, MEM)); pos += size
    for f, w in first:
        events.append((f, 0, " " + w + " "))
    return "".join(t for _, _, t in sorted(events)), sorted(skip)


def replace_words(m, rows, pred, lab):
    """Argmax-wrong words of each row as (word, start, end) for replace_layout (same extraction as hint_backgrounds)."""
    tok, out = m.tok, []
    for b, r in enumerate(rows):
        ctx = r["context"]
        enc = tok(ctx, add_special_tokens=False, return_offsets_mapping=True)
        ids = enc.input_ids[:MAX_CONTEXT_TOKENS_RATIO]
        offs = enc.offset_mapping[:len(ids)]
        pos = (lab[b] != -100).nonzero().squeeze(1)[:len(ids)]
        wrong = (pred[b, pos] != lab[b, pos]).nonzero().squeeze(1).tolist()
        words, seen = [], set()
        for i in wrong:
            sp = word_span(ctx, *offs[i])
            if sp and sp not in seen:
                seen.add(sp); words.append((ctx[sp[0]:sp[1]], sp[0], sp[1]))
        out.append(words)
    return out


def skip_tensor(comp_ids, comp_mask, skips):
    """[batch, seq] bool mask over the (left-padded) compressor input from per-row skipped passage token indices."""
    t = torch.zeros_like(comp_ids, dtype=torch.bool)
    for b, sk in enumerate(skips):
        off = int((comp_mask[b] == 0).sum())  # left padding
        for j in sk:
            t[b, off + j] = True
    return t


def load_hint_store(path):
    """{hint_key(context): background} from a product/hint_dump.py jsonl."""
    with open(path) as f:
        return {d["key"]: d["bg"] for d in map(json.loads, f)}
