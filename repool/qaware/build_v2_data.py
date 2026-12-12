"""v2 data (2026-12-08, ). Same QGC questions and passages as v1 (data/qaware/qgc/*_shuf.jsonl), with:
  * passages cut at 160 Llama tokens at encoding time (train_md.DOC_TOK = 160, = the <MEM> compressors' pretraining window);
  * questions whose GOLD passage(s) exceed 160 tokens are dropped (no gold text is ever cut; distractors may be cut);
  * train: balanced 8,800 questions per dataset (26,400), interleaved in a fixed random order (the v1 file was ordered by dataset);
  * kd:    the first 6,400 per dataset of that order (19,200) = rows for allocator training and for every distillation teacher;
  * test:  the first 1,000 kept questions of each test file (same order as v1; questions without a gold passage are kept, as in v1).
Outputs data/qaware/v2/{train.jsonl, kd.jsonl, test_nq.jsonl, test_tqa.jsonl, test_hqa.jsonl, README.txt}.
Teacher answers are looked up by id in data/qaware/qgc/teacher_llama3b_train.jsonl (pass it with --answers)."""
import json, random, collections, os
from transformers import AutoTokenizer

SRC = "data/qaware/qgc"; OUT = "data/qaware/v2"; CAP = 160; N_TRAIN = 8800; N_KD = 6400; N_TEST = 1000
tok = AutoTokenizer.from_pretrained("unsloth/Llama-3.2-3B-Instruct")
L = lambda d: len(tok(d, add_special_tokens=False).input_ids)


def keep(r, need_gold=True):
    """need_gold: training rows must have a gold passage (as in v1); test rows without one stay (real questions, as in v1)."""
    g = [bool(x) for x in r["gold"]]
    return (any(g) or not need_gold) and all(L(d) <= CAP for d, x in zip(r["docs"], g) if x)


def main():
    os.makedirs(OUT, exist_ok=True); rep = []
    by = collections.defaultdict(list); tot = collections.Counter()
    for l in open(f"{SRC}/train_shuf.jsonl"):
        r = json.loads(l); tot[r["source"]] += 1
        if keep(r):
            by[r["source"]].append(r)
    rng = random.Random(0); train, kd = [], []
    for s in ("nq", "tqa", "hqa"):
        rows = by[s]; rng.shuffle(rows); assert len(rows) >= N_TRAIN, (s, len(rows))
        rep.append(f"train {s}: {tot[s]} -> kept {len(rows)} (gold <= {CAP} tok) -> used {N_TRAIN}, kd {N_KD}")
        train += rows[:N_TRAIN]; kd += rows[:N_KD]
    rng.shuffle(train); rng.shuffle(kd)  # interleave datasets
    for name, rows in (("train", train), ("kd", kd)):
        with open(f"{OUT}/{name}.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    for s in ("nq", "tqa", "hqa"):
        allr = [json.loads(l) for l in open(f"{SRC}/test_{s}_shuf.jsonl")]; k = [r for r in allr if keep(r, need_gold=False)]
        assert len(k) >= N_TEST, (s, len(k))
        with open(f"{OUT}/test_{s}.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in k[:N_TEST])
        rep.append(f"test {s}: {len(allr)} -> kept {len(k)} -> first {N_TEST}")
    tr_q = {r["question"].strip().lower() for r in train}
    for s in ("nq", "tqa", "hqa"):
        te = [json.loads(l)["question"].strip().lower() for l in open(f"{OUT}/test_{s}.jsonl")]
        rep.append(f"overlap train/test {s}: {sum(q in tr_q for q in te)}")
    rep.append(f"train mix {dict(collections.Counter(r['source'] for r in train))} | kd mix {dict(collections.Counter(r['source'] for r in kd))}")
    open(f"{OUT}/README.txt", "w").write(__doc__ + "\n" + "\n".join(rep) + "\n"); print("\n".join(rep))


if __name__ == "__main__":
    main()
