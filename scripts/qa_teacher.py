"""Distillation targets: the uncompressed generator (the QA upper bound) answers each question from the raw passage.

Same model, prompt and decoding as the upper bound in scripts/qa_eval.py --uncompressed (QA Collator, greedy,
--max_new_tokens 32), so a student trained on these answers is compared with exactly the model it imitates.
Rows are selected as scripts/train.py does (load_rows: shuffle with --seed, keep the first --n).

usage (ragtrain env):
  python scripts/qa_teacher.py --data data/processed/pisco_qca_train.jsonl --n 44800 --out data/processed/qa_teacher_Qwen3.5-4B_train44800.jsonl
  python scripts/qa_teacher.py --data data/processed/pisco_qca_val.jsonl --n 500 --out data/processed/qa_teacher_Qwen3.5-4B_val500.jsonl
out: jsonl of {id, target}; train with scripts/train.py --answers <train> --answers covers val too (pass a merged file)
"""
import argparse
import json
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from train import load_rows
from src.compress.data import Collator
from src.compress.model import CompressRAG


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_new_tokens", type=int, default=32)
    ap.add_argument("--multi_doc", action="store_true", help="read all passages of row[\"contexts\"]")
    ap.add_argument("--out", required=True)
    ap.add_argument("--reuse", default=None, help="earlier output of this script: its answers are copied, not regenerated")
    args = ap.parse_args()

    rows = load_rows(args.data, args.n, args.seed)
    old = {}
    if args.reuse:
        old = {r["id"]: r for r in map(json.loads, open(args.reuse))}
        print(f"reusing {sum(r['id'] in old for r in rows)} answers from {args.reuse}")
    model = CompressRAG(args.backbone, compress=False).cuda().eval()
    collate = Collator(model, "qa", for_generation=True, multi_doc=args.multi_doc)
    t0 = time.time()
    with open(args.out + ".tmp", "w") as f:
        f.writelines(json.dumps(old[r["id"]], ensure_ascii=False) + "\n" for r in rows if r["id"] in old)
        rows = [r for r in rows if r["id"] not in old]
        for i in range(0, len(rows), args.batch_size):
            chunk = rows[i:i + args.batch_size]
            batch = {k: v.cuda() for k, v in collate(chunk).items()}
            with torch.no_grad():
                preds = model.generate(**batch, max_new_tokens=args.max_new_tokens)
            f.writelines(json.dumps({"id": r["id"], "target": p}, ensure_ascii=False) + "\n" for r, p in zip(chunk, preds))
            if i // args.batch_size % 50 == 0:
                done = i + len(chunk)
                print(f"{done}/{len(rows)}  eta {(time.time() - t0) / done * (len(rows) - done) / 60:.0f} min", flush=True)
    os.replace(args.out + ".tmp", args.out)


if __name__ == "__main__":
    main()
