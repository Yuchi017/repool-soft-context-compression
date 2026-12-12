# RePool: Store Once, Allocate per Query for Soft Context Compression

Research code for **RePool**, a soft context compressor for retrieval-augmented generation whose compressed store is
written once, without the question, and can be **re-pooled at query time** to any number of vectors per passage.

> Paper in preparation. This repository holds the code only; results, checkpoints and data splits will follow with the paper.

## Idea

Soft context compression replaces each retrieved passage with a few continuous vectors that the LLM reads in place of
the text. With a fixed vector budget, the question is how many vectors each passage should get.

- **Online, query-aware compressors** see the question while compressing, so every query needs a new compression pass
  over all retrieved passages.
- **Offline, fixed-ratio compressors** compress once, but give every passage the same number of vectors whatever the
  question is.

RePool separates the two steps:

1. **Store once (offline, query-agnostic).** A compressor LLM encodes each passage alone. Its token states are kept
   (optionally pre-pooled by 2, 4 or 8 to save space).
2. **Score (query time).** A small scorer rates each passage for the question. The default is a text reranker; the
   code also has scorers that read the stored vectors directly.
3. **Allocate.** The budget is split softly, `k_i ∝ n_i · softmax(z(s) / τ)`, where `n_i` is the passage length and
   `z(s)` the standardised scores. Low-scoring passages keep a coarse summary instead of being dropped.
4. **Re-pool.** Each passage's stored states are mean-pooled into its `k_i` vectors. No compressor pass is needed.
5. **Read.** One reader, trained once at many compression ratios and then frozen, answers from the pooled vectors.

Because the allocation is applied after compression, different allocation signals can be compared on the same store,
reader and budget.

## What is in the code

| Path | Contents |
|---|---|
| `src/compress/model.py` | Compressor + reader on one backbone (two LoRA adapters, MLP connector), pooled-state compression, optional separate larger reader |
| `src/compress/data.py`, `src/compress/alloc.py` | Prompt formats, collation, allocation utilities |
| `scripts/train.py` | Compressor pretraining by reconstruction at mixed ratios |
| `scripts/qa_teacher.py` | Teacher answers from the uncompressed backbone (distillation targets) |
| `repool/qaware/train_md.py` | Multi-document reader training, allocation, re-pooling and evaluation (uniform, soft, top-N, two-stage stores) |
| `repool/qaware/arch.py` | Store construction, merge-based re-pooling, budget allocation |
| `repool/qaware/rerank_text_scores.py` | Text scorers (MiniLM, monoT5): off the shelf, fine-tuned on passage labels, or distilled from reader signals |
| `repool/qaware/grad_scores.py`, `grad_train_scores.py` | Answer-gradient signal: share of the gradient norm of the answer loss per passage, used as a label for training a scorer without passage annotations |
| `repool/qaware/minilm_alloc.py`, `t5_alloc.py`, `set_alloc.py`, `qwen_alloc.py` | Scorers that read the stored vectors instead of text |
| `repool/qaware/dast_scores.py` | Question-agnostic signals (surprisal, reconstruction loss, DAST-style rule) |
| `repool/qaware/latency_batch.py` | Throughput benchmark under batched serving, against online compressors |

`train_md.py` also contains re-implementations of the online baselines used for comparison (QGC-style, OSCAR-style,
AdaMem-style, DAST-style), trained on the same backbone and data.

## Setup

```bash
pip install -r requirements.txt
```

Experiments were run with Llama-3.2-3B-Instruct and Qwen3-4B-Instruct on single 48 GB GPUs.

## Data format

One JSON object per line:

```json
{"id": "...", "question": "...", "answers": ["..."], "docs": ["passage 1", "..."],
 "gold": [false, true, "..."], "target": "teacher answer", "ce": [0.1, 2.3, "..."]}
```

`docs` are the retrieved passages, `gold` marks answer passages (used only for analysis and for the fine-tuned
scorers), `target` is the distillation answer, and `ce` holds the scorer's score per passage.

## Pipeline

```bash
# 1. pretrain the compressor by reconstruction (mixed ratios)
python scripts/train.py --stage recon --backbone meta-llama/Llama-3.2-3B-Instruct ...

# 2. train the reader on multi-document QA at many ratios, then freeze it
python repool/qaware/train_md.py --arch ours --init <compressor> --rr_q none \
    --qa_ratios 4,8,16,32,64 --recon_w 0.5 --recon_ratios 4,8,16,32,64 \
    --train <train.jsonl> --answers <teacher.jsonl> --out <reader>

# 3. score the passages with a text reranker (writes the scores into the test files)
python repool/qaware/rerank_text_scores.py --scorer monot5 --model castorini/monot5-large-msmarco-10k \
    --in_file <data_dir>/test_nq.jsonl --out_file <data_dir>/test_nq_mt5.jsonl --field ce

# 4. evaluate: uniform vs soft allocation vs top-5, at overall ratio 16
python repool/qaware/train_md.py --eval <reader>/final --arch ours --store r1 --len_budget \
    --test_dir <data_dir> --tests nq_mt5,tqa_mt5,hqa_mt5 --modes uniform,teacher,top5 --m_per 8
```

`--m_per` is the number of vectors per 128 passage tokens (16 / 8 / 4 = overall ratio 8 / 16 / 32).

To train a scorer from the reader's answer gradient instead of passage labels:

```bash
python repool/qaware/grad_train_scores.py --ckpt <reader>/final --train_in <kd.jsonl> --train_out <kd_grad.jsonl> --target gold --field dast_g
python repool/qaware/rerank_text_scores.py --scorer minilm --loss ce --train <kd_grad.jsonl> --target dast_g --dir <data_dir> --tests nq,tqa,hqa --tag tgg
```

## Status

This is research code released as is: scripts carry many experimental switches, and some optional code paths refer
to modules that are not part of this release. A cleaned version with checkpoints and data preparation will be
released with the paper.

## License

MIT.
