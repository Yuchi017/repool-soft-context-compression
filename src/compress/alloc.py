"""Token-level capacity allocation from the reconstruction residual (stage 3, 2026-11-26).

Budget: a passage of L tokens at ratio r gets B = ceil(L / r) slots, as a fixed-ratio model would. A slot is one pooled
vector or one raw-text token. Pass 1 compresses at the fixed ratio and reads, teacher-forced, the residual of every
passage token (bits, -log2 p) and whether its argmax is wrong. Then:
  raw words  : words holding an argmax-wrong token (as the kept words of the paper's section on which tokens to keep)
               are NOT pooled; they appear as raw text at their place. Cost = their tokens. Capped at raw_cap x B.
  vectors    : the remaining V = B - raw cost slots are vectors. The pooled tokens are cut into V chunks of about equal
               weight, w_t = signal_t + floor, chunks of 1..max_len tokens, raw words acting as chunk boundaries.
Modes: "residual" (signal = residual), "surprisal" (signal = b_need, raw-text difficulty: DAST / AdmTree-style signal),
"random" (random weights and random raw words of the same token cost), "fixed" (the fixed-ratio chunks, no raw),
"segment" (DAST-like: 32-token segments get vectors in proportion to their signal mass, equal chunks inside, no raw).
raw=False keeps every token pooled (vectors only).
"""
import math, random, re
import torch

MEM = "<MEM>"


def passage_words(tok, ctx, n):
    """\\S+ words of the first n tokens: [(text, token indices)]."""
    enc = tok(ctx, add_special_tokens=False, return_offsets_mapping=True)
    offs = enc.offset_mapping[:n]
    out, j = [], 0
    for mt in re.finditer(r"\S+", ctx):
        idx = []
        while j < n and offs[j][1] <= mt.start():
            j += 1
        k = j
        while k < n and offs[k][0] < mt.end():
            idx.append(k); k += 1
        if idx:
            out.append((mt.group(), idx))
    return out


def split_run(w, c, max_len):
    """Cut one run of token weights w into exactly c contiguous chunks of about equal weight, sizes 1..max_len.
    Greedy with a feasibility window: chunk k ends where the cumulative weight is closest to (k+1)/c of the total,
    among the ends that still leave the remaining tokens splittable into the remaining chunks."""
    n = len(w)
    c = max(min(c, n), -(-n // max_len))
    cum, acc = [0.0], 0.0
    for x in w:
        acc += x; cum.append(acc)
    tot, sizes, start = acc, [], 0
    for k in range(c):
        rem = c - k - 1  # chunks after this one
        lo = max(start + 1, n - rem * max_len)
        hi = min(start + max_len, n - rem)
        target = tot * (k + 1) / c
        e = min(range(lo, hi + 1), key=lambda e: abs(cum[e] - target))
        sizes.append(e - start); start = e
    return sizes


def allocate(tok, ctx, n, ratio, signal=None, wrong=None, mode="residual", raw=False, rng=None, floor=0.1,
             max_len=32, raw_cap=0.5, seg=32, n_vec=None):
    """-> (spans, background, info). spans: chunks as lists of passage-token indices (pool_spans); background: the
    decoder's passage slot (<MEM> per chunk, raw words in place)."""
    rng = rng or random.Random(0)
    B = max(1, math.ceil(n / ratio)) if n_vec is None else max(1, min(n, int(n_vec)))  # n_vec: budget set from outside
    if mode == "segrand":
        spans = allocate_segrand(n, ratio, rng, n_vec=n_vec, max_len=max_len)
        return spans, MEM * len(spans), {"vectors": len(spans), "raw_tokens": 0, "raw_words": [], "budget": B}
    if mode == "center":
        spans = allocate_center(n, ratio, signal, max_len=max_len, n_vec=n_vec, floor=floor)
        return spans, MEM * len(spans), {"vectors": len(spans), "raw_tokens": 0, "raw_words": [], "budget": B}
    if mode == "fixed":
        k = B; q, r = divmod(n, k)
        sizes = [q + 1] * r + [q] * (k - r)
        spans, s = [], 0
        for z in sizes:
            spans.append(list(range(s, s + z))); s += z
        return spans, MEM * len(spans), {"vectors": len(spans), "raw_tokens": 0, "raw_words": []}
    sig = list(signal) if signal is not None else [0.0] * n
    sig = (sig + [0.0] * n)[:n]
    if mode == "random":
        # heavy-tailed random weights with a per-passage spread (11-27: iid exponential weights gave near-uniform chunks,
        # 0% singletons; sigma ~ U(0, 2.5) covers mild to more uneven than the CE allocation)
        sd = rng.uniform(0.0, 2.5)
        sig = [0.1 * math.exp(rng.gauss(0.0, sd)) for _ in range(n)]
    W = passage_words(tok, ctx, n)
    # ---- raw words
    raw_words = []
    if raw and mode != "segment":
        cand = [(t, idx) for t, idx in W if wrong is not None and any(wrong[i] for i in idx if i < len(wrong))]
        cost = lambda t: len(tok(" " + t, add_special_tokens=False).input_ids)
        budget_raw = sum(cost(t) for t, _ in cand)
        if mode in ("surprisal", "random"):  # same raw cost as the residual rule, other words
            score = {i: (max(sig[j] for j in idx) if mode == "surprisal" else rng.random()) for i, (t, idx) in enumerate(W)}
            cand, used = [], 0
            for i in sorted(score, key=lambda i: -score[i]):
                c = cost(W[i][0])
                if used + c <= budget_raw:
                    cand.append(W[i]); used += c
        cand.sort(key=lambda w: -max(sig[i] for i in w[1]))
        used = 0
        for t, idx in cand:
            c = cost(t)
            if used + c > raw_cap * B:
                continue
            raw_words.append((t, idx)); used += c
    def layout_runs(rw):
        rs = {i for _, idx in rw for i in idx}
        runs, cur = [], []
        for i in range(n):
            if i in rs:
                if cur:
                    runs.append(cur); cur = []
            else:
                cur.append(i)
        if cur:
            runs.append(cur)
        return runs, sum(len(tok(" " + t, add_special_tokens=False).input_ids) for t, _ in rw)
    while True:  # too little room for vectors: drop the lowest-signal raw word (raw_words is sorted high -> low)
        runs, raw_cost = layout_runs(raw_words)
        need = max(sum(-(-len(r) // max_len) for r in runs), len(runs), 1)
        if B - raw_cost >= need or not raw_words:
            break
        raw_words.pop()
    V = max(B - raw_cost, need)
    total = sum(len(r) for r in runs)
    V = min(V, total)
    # ---- vectors per run
    if mode == "segment":
        units = [list(range(s, min(n, s + seg))) for s in range(0, n, seg)]
        mass = [sum(sig[i] + floor for i in u) for u in units]
    else:
        units = runs
        mass = [sum(sig[i] + floor for i in u) for u in units]
    lo = [-(-len(u) // max_len) for u in units]
    hi = [len(u) for u in units]
    alloc = list(lo)
    left = V - sum(alloc)
    tot_m = sum(mass) or 1.0
    want = [V * m / tot_m for m in mass]
    while left > 0:  # largest shortfall first, within the run's size
        i = max((i for i in range(len(units)) if alloc[i] < hi[i]), key=lambda i: want[i] - alloc[i], default=None)
        if i is None:
            break
        alloc[i] += 1; left -= 1
    spans = []
    for u, c in zip(units, alloc):
        if mode == "segment":
            q, r = divmod(len(u), c); sizes = [q + 1] * r + [q] * (c - r)
        else:
            sizes = split_run([sig[i] + floor for i in u], c, max_len)
        s = 0
        for z in sizes:
            spans.append(u[s:s + z]); s += z
    # ---- background: a <MEM> at each chunk's last token, a raw word at its first token
    ev = [(sp[-1], 1, MEM) for sp in spans] + [(idx[0], 0, " " + t + " ") for t, idx in raw_words]
    bg = re.sub(r"  +", " ", "".join(x for _, _, x in sorted(ev)))
    return spans, bg, {"vectors": len(spans), "raw_tokens": raw_cost, "raw_words": [t for t, _ in raw_words],
                       "budget": B}


def allocate_center(n, ratio, signal, hard=1.0, pad=1, max_hard_share=0.5, floor=0.1, max_len=32, n_vec=None):
    """Hard-token-centred chunks (2026-11-27, from the chunk-position analysis: causal mean pooling dilutes the LAST
    token of a chunk, and > 2-bit tokens cluster there). Tokens with CE > `hard` bits are grouped (neighbours within
    one token merge), padded by `pad` tokens on each side so the hard tokens sit in the MIDDLE of a small chunk
    (this also keeps h_{t-1}, which predicts token t in a causal encoder, with it). Highest-CE groups first, at most
    max_hard_share of the budget. The other tokens are cut into the remaining chunks by equal CE mass (split_run).
    Returns spans (lists of token indices, in order)."""
    B = max(1, math.ceil(n / ratio)) if n_vec is None else max(1, min(n, int(n_vec)))
    sig = (list(signal) + [0.0] * n)[:n]
    hot = [t for t in range(n) if sig[t] > hard]
    groups, cur = [], []
    for t in hot:  # cluster hard tokens that are at most one token apart (pieces of one rare name)
        if cur and t - cur[-1] > 2:
            groups.append(cur); cur = []
        cur.append(t)
    if cur:
        groups.append(cur)
    cand = []
    for g in groups:
        lo, hi = max(0, g[0] - pad), min(n - 1, g[-1] + pad)
        span = list(range(lo, hi + 1))
        while len(span) > max_len:  # a very long hard run: keep the hardest window
            span = span[1:] if sig[span[0]] <= sig[span[-1]] else span[:-1]
        cand.append((max(sig[t] for t in g), span))
    cand.sort(key=lambda c: -c[0])
    chosen, taken = [], set()
    for _, span in cand:
        if len(chosen) >= max_hard_share * B:
            break
        span = [t for t in span if t not in taken]
        if not span or span != list(range(span[0], span[-1] + 1)):
            continue
        chosen.append(span); taken.update(span)
    def runs_of(ch):
        tk = {t for sp in ch for t in sp}
        out, cur = [], []
        for t in range(n):
            if t in tk:
                if cur:
                    out.append(cur); cur = []
            else:
                cur.append(t)
        if cur:
            out.append(cur)
        return out
    while True:  # leave enough chunks for the rest; drop the weakest hard chunks otherwise
        runs = runs_of(chosen)
        need = sum(-(-len(r) // max_len) for r in runs)
        if B - len(chosen) >= max(need, 1 if runs else 0) or not chosen:
            break
        chosen.pop()
    V = max(B - len(chosen), need)
    V = min(V, sum(len(r) for r in runs)) if runs else 0
    spans = list(chosen)
    if runs:
        mass = [sum(sig[t] + floor for t in r) for r in runs]
        lo = [-(-len(r) // max_len) for r in runs]; hi = [len(r) for r in runs]
        alloc = list(lo); left = V - sum(alloc); tm = sum(mass) or 1.0
        want = [V * x / tm for x in mass]
        while left > 0:
            i = max((i for i in range(len(runs)) if alloc[i] < hi[i]), key=lambda i: want[i] - alloc[i], default=None)
            if i is None:
                break
            alloc[i] += 1; left -= 1
        for r, c in zip(runs, alloc):
            sizes = split_run([sig[t] + floor for t in r], c, max_len); s = 0
            for z in sizes:
                spans.append(r[s:s + z]); s += z
    spans.sort(key=lambda sp: sp[0])
    return spans


def allocate_segmix(n, ratio, rng, B, seg_mult=4):
    """Segments of exactly seg_mult x ratio tokens (+ a remainder segment at the base ratio); every full segment starts at
    k = seg_mult vectors (local ratio = ratio) and random budget-preserving trades double one segment's k while halving
    one segment of twice its k or two segments of equal k -> every local ratio stays a power-of-two multiple of the base
    ratio (ratio / 4 .. ratio * 4), total = B. Near-equal chunks inside each segment. Returns spans."""
    ratio = int(round(ratio)); S = seg_mult * ratio; G = n // S; R = n - G * S
    if G < 2:
        q, r = divmod(n, B); out, a = [], 0
        for z in [q + 1] * r + [q] * (B - r):
            out.append(list(range(a, a + z))); a += z
        return out
    k = [seg_mult] * G; kmin, kmax = 1, seg_mult * 2
    # 12-01: integer +-1 trades (the DP oracle on 11-27 / 12-01 picks k within +-1..2 of uniform; power-of-two jumps were
    # too coarse: DP with k in {1,2,4,8,16} lost to fixed, with integer k it won by 22%)
    for _ in range(rng.randint(0, 3 * G)):
        a, b = rng.sample(range(G), 2)
        if k[a] < kmax and k[b] > kmin:
            k[a] += 1; k[b] -= 1
    k_rem = B - sum(k)
    lens = [S] * G + ([R] if R else []); ks = k + ([max(1, k_rem)] if R else [])
    if not R and k_rem != 0:
        ks[-1] = max(1, ks[-1] + k_rem)
    spans, a = [], 0
    for L, kg in zip(lens, ks):
        kg = max(1, min(kg, L)); qq, rr = divmod(L, kg); s0 = a
        for z in [qq + 1] * rr + [qq] * (kg - rr):
            spans.append(list(range(s0, s0 + z))); s0 += z
        a += L
    return spans


def allocate_segrand(n, ratio, rng, n_vec=None, seg_mult=4, lo_ratio=None, hi_ratio=None, max_len=32):
    """Segment-level random allocation (2026-11-27, trains the reader for the oracle segment RD): the passage is cut into
    round(n / (seg_mult * ratio)) near-equal segments; each segment draws a local ratio log-uniform in [lo_ratio,
    hi_ratio]; vectors per segment ~ length / local ratio, rescaled to the budget ceil(n/r) (largest remainder, every
    chunk 3..max_len tokens where possible); near-equal chunks inside each segment. Returns spans."""
    import os as _os
    rel = _os.environ.get("SEGRAND_REL")  # 11-28 joint rerun: local ratio log-uniform in [ratio / REL, ratio * REL]
    if rel:
        lo_ratio, hi_ratio = ratio / float(rel), ratio * float(rel)
    lo_ratio = float(_os.environ.get("SEGRAND_LO", 4.0)) if lo_ratio is None else lo_ratio
    hi_ratio = float(_os.environ.get("SEGRAND_HI", 32.0)) if hi_ratio is None else hi_ratio
    B = max(1, math.ceil(n / ratio)) if n_vec is None else max(1, min(n, int(n_vec)))
    max_len = max(max_len, int(float(_os.environ.get("SEGRAND_MAXMULT", 1.5)) * ratio))  # at ratio 32 the mean chunk is already 32: allow up to 48 to vary
    G = max(1, round(n / (seg_mult * ratio))); q, r = divmod(n, G)
    lens = [q + 1] * r + [q] * (G - r)
    if _os.environ.get("SEGMIX"):  # 11-30 segment mix with TRAINED local ratios only (exact budget)
        return allocate_segmix(n, ratio, rng, B, seg_mult)
    w = [L / math.exp(rng.uniform(math.log(lo_ratio), math.log(hi_ratio))) for L in lens]
    lo = [max(1, -(-L // max_len)) for L in lens]; hi = [max(lo[g], L // 3 if L >= 3 else L) for g, L in enumerate(lens)]
    if sum(lo) > B:  # tiny budgets: fall back to floor bounds
        lo = [max(1, L // max_len) for L in lens]
    k = list(lo); left = B - sum(k); tw = sum(w) or 1.0; want = [B * x / tw for x in w]
    while left > 0:
        cand = [g for g in range(G) if k[g] < hi[g]] or [g for g in range(G) if k[g] < lens[g]]
        if not cand:
            break
        g = max(cand, key=lambda g: want[g] - k[g]); k[g] += 1; left -= 1
    spans, a = [], 0
    for L, kg in zip(lens, k):
        kg = max(1, min(kg, L)); qq, rr = divmod(L, kg); s0 = a
        for z in [qq + 1] * rr + [qq] * (kg - rr):
            spans.append(list(range(s0, s0 + z))); s0 += z
        a += L
    return spans


def residual_from_logits(logits, labels, n_list):
    """Teacher-forced pass 1 -> per row: residual bits of the first n passage tokens, argmax-wrong flags."""
    with torch.no_grad():
        lg, lab = logits[:, :-1], labels[:, 1:]
        lp = torch.log_softmax(lg.float(), -1).gather(2, lab.clamp_min(0)[..., None]).squeeze(-1)
        wrong = lg.argmax(-1) != lab
    out = []
    for b, n in enumerate(n_list):
        pos = (lab[b] != -100).nonzero().squeeze(1)[:n]
        out.append(((-lp[b, pos] / math.log(2)).clamp_min(0).tolist(), wrong[b, pos].tolist()))
    return out


def fixed_spans(m, ids, mask, ratio):
    """The fixed-ratio chunks of every row (row_chunks), as index lists for pool_spans."""
    keep = mask.bool() & (ids != m.mem_id)
    out = []
    for b in range(ids.size(0)):
        sizes = m.row_chunks(ids[b][keep[b]].tolist(), ratio)
        sp, s = [], 0
        for z in sizes:
            sp.append(list(range(s, s + z))); s += z
        out.append(sp)
    return out


def prior_signal(m, coll, rows, n_list, device):
    """b_need: surprisal of each passage token for the decoder without vectors (same recon prompt, empty slot)."""
    prior = coll._decode(rows, {}, [""] * len(rows))
    with torch.no_grad():
        m._use("decoder")
        ids = prior["dec_ids"].to(device)
        logits = m.model(input_ids=ids, attention_mask=prior["dec_mask"].to(device)).logits
        out = residual_from_logits(logits, prior["labels"].to(device), n_list)
        del logits
    return [r for r, _ in out]


def alloc_generation_inputs(m, coll_train, coll_gen, rows, ratio, mode="residual", raw=False, rng=None, weighted=False,
                            **kw):
    """Evaluation (no grad): pass 1 at the fixed ratio -> residual -> allocation -> generation inputs with the
    allocated vectors (model.generate(..., mem=...)). Returns (batch, infos)."""
    dev = next(m.parameters()).device
    tb = {k: v.to(dev) for k, v in coll_train(rows).items() if torch.is_tensor(v)}
    ids, mask = tb["comp_ids"], tb["comp_mask"]
    n_list = mask.sum(1).tolist()
    with torch.no_grad():
        m.ratio = ratio
        h = m.encode(ids, mask)
        if mode == "fixed":
            spans = fixed_spans(m, ids, mask, ratio)
            infos = [{"vectors": len(s), "raw_tokens": 0, "raw_words": []} for s in spans]
            bgs = [MEM * len(s) for s in spans]
        else:
            mem = m.pool_spans(h, ids, mask, fixed_spans(m, ids, mask, ratio))
            m._use("decoder")
            logits = m.model(inputs_embeds=m.decoder_embeds(tb["dec_ids"], mem), attention_mask=tb["dec_mask"]).logits
            rw = residual_from_logits(logits, tb["labels"], n_list)
            del logits
            sig = prior_signal(m, coll_train, rows, n_list, dev) if mode in ("surprisal", "segment_surprisal") else None
            spans, bgs, infos = [], [], []
            for b, r in enumerate(rows):
                res, wrong = rw[b]
                md = "segment" if mode.startswith("segment") else mode
                sp, bg, info = allocate(m.tok, r["context"], n_list[b], ratio, sig[b] if sig else res, wrong, md, raw,
                                        rng, **kw)
                spans.append(sp); bgs.append(bg); infos.append(info)
        wts = [[x + 0.1 for x in rw[b][0]] for b in range(len(rows))] if weighted and mode != "fixed" else None
        mem = m.pool_spans(h, ids, mask, spans, wts)
    gb = coll_gen._decode(rows, {}, bgs)
    gb = {k: v.to(dev) for k, v in gb.items()}
    gb["mem"] = mem
    return gb, infos
