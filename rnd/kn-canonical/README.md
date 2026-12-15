---
title: Kneser-Ney on the canonical split, scored as the canonical evaluation scores models
kind: baseline
status: concluded
outcome: n/a
question: >-
  The paper compares the d64/L2 model with Kneser-Ney, but the KN figure on record (4.114,
  rnd/kn-shakespeare-baseline) was built on another carve of the corpus and scored by
  KenLM's sentence protocol, which left out the newlines. What does KN score on the
  canonical split's 10 held-out chunks when every byte is scored the way lm-eval scores the
  models?
answer: >-
  It depends on the context the evaluation gives it. Under the canonical rolling protocol
  (disjoint 16-character windows, so 5 of every 16 characters have 5 or fewer characters
  of context), one KN model scores 4.968 at best (order 6), worse than the 16-epoch d64/L2
  model's 4.854, because a truncated context falls to KN's lower orders, which hold
  continuation counts. Scoring each character with the KN model whose order matches the
  context it has gives 4.372. With 16 characters of context for every target, KN order 7
  scores 3.866 against the model's 4.319. Used either way, KN leads the model by 0.10-0.11
  nats, and by 0.01-0.14 at every context length. 4.372 was below every canonical rolling
  score under rnd/ (lowest 4.497, a d128/L6 model; d64/L2 4.511). Deeper minibatch-trained
  models went below it on 2026-12-15 (rnd/layers-per-depth: d64/L16 4.233 and 4.302,
  d128/L4 4.361 and 4.337).
headline:
- label: 'KN, order matched to the context (up to 7), canonical rolling windows'
  metric: rolling byte PPL (canonical protocol replicated, 10 held-out chunks)
  value: 4.372
- label: 'KN order 7, 16 characters of context for every target'
  metric: fixed-window byte PPL (as agpt_fixed_token_perplexity)
  value: 3.866
- label: 'KN order 6, one model, canonical rolling windows'
  metric: rolling byte PPL (canonical protocol replicated, 10 held-out chunks)
  value: 4.968
opened: 2026-12-02
updated: 2026-12-15
code: main
eval: canonical
family: count-prior
tags: [baseline, evaluation, kneser-ney]
related: [kn-shakespeare-baseline, tree-in-weights, scale-vs-kn]
---

# Kneser–Ney on the canonical split

The user asked (2026-12-02) that the paper's KN comparison be put on the same footing as
its model numbers. `kn_canonical.py` (CPU, one minute) writes `kn_canonical.json`.

## Setup

- **Model.** KenLM's `lmplz` (interpolated modified Kneser–Ney), `tools/kenlm` at
  `4cb443e`, built with `KENLM_MAX_ORDER=12`. It is trained on the canonical split's
  training text (`data/.splits/4fa9aec1db6b3aea/train_corpus.txt`, 1,059,634 bytes) as one
  sequence of byte tokens, newlines included. `lmplz` rejects the 1-gram discounts (65
  character types), so `--discount_fallback` substitutes D1 0.5, D2 1, D3+ 1.5 for the
  1-grams only.
- **Scoring.** Each of the 10 held-out chunks (5,576 bytes each) is scored separately, and
  every byte is predicted (55,760). Byte PPL is exp(total NLL / total bytes), as lm-eval's
  `byte_perplexity`. Three ways:
  - **rolling** replicates lm-eval's `loglikelihood_rolling` for a model with max_length
    16: `lm_eval.utils.get_rolling_token_windows` (lm-eval 0.4.12) with the newline as
    the prefix token (agpt_hf's BOS) and context_len 1, made disjoint. A character's
    context is what the model would see in its window: 1 to 16 characters.
  - **fixed** replicates `agpt_fixed_token_perplexity`: targets 16 to the end of each
    chunk, each with its 16 preceding characters.
  - **full** scores every byte with all of its chunk's preceding characters.
- **Check of the protocol.** The same window code runs the HF checkpoint of
  `rnd/one-pass-gap/20261115T015547-cv-e16-lr0-006` (the 16-epoch d64/L2 model of
  `rnd/tree-in-weights`) and gives 4.853732614706931, its `result.json` value to every
  digit.

## Results

Byte PPL by order:

| Order | rolling | fixed | full |
|---:|---:|---:|---:|
| 2 | 11.646 | 11.640 | 11.646 |
| 3 | 7.328 | 6.807 | 6.811 |
| 4 | 5.575 | 4.783 | 4.787 |
| 5 | 5.048 | 4.085 | 4.089 |
| 6 | **4.968** | 3.898 | 3.903 |
| 7 | 4.992 | **3.866** | **3.870** |
| 8 | 5.031 | 3.877 | 3.881 |
| 9 | 5.056 | 3.889 | 3.894 |
| 10 | 5.063 | 3.890 | 3.895 |
| 12 | 5.067 | 3.889 | 3.893 |

The 16-epoch d64/L2 model: rolling 4.854, fixed 4.319.

Rolling loss by the characters of context a target has (nats; 3,480–3,490 targets each).
"Matched" scores a target with k characters of context by the order-(k+1) model, up to
order 7:

| Context | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 10 | 12 | 14 | 16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| d64/L2 model | 2.499 | 2.060 | 1.667 | 1.508 | 1.453 | 1.424 | 1.477 | 1.504 | 1.451 | 1.452 | 1.451 |
| KN order 7 | 3.109 | 2.520 | 2.027 | 1.704 | 1.505 | 1.308 | 1.357 | 1.383 | 1.351 | 1.368 | 1.354 |
| KN matched | 2.487 | 1.968 | 1.560 | 1.400 | 1.323 | 1.308 | 1.357 | 1.383 | 1.351 | 1.368 | 1.354 |

Matched orders give rolling byte PPL 4.400 up to order 6, **4.372** up to 7 and 4.381 up
to 8.

## Reading

- **The protocol decides which looks better, and the reason is KN's lower orders.** In a
  KN model only the top order holds raw counts. The lower orders hold continuation counts
  (how many different characters precede a context), which are right for backing off and
  poor for predicting alone. The rolling protocol starts every 16-character window with one
  character of context, so a single order-7 model predicts 5 of every 16 characters from
  its lower orders: with 1–4 characters of context it is 0.20–0.61 nats behind the model.
  That puts one KN model at 4.97–4.99, behind the model's 4.854.
- **Used as an n-gram model should be, KN is ahead by about 0.1 nats.** With the order
  matched to the context, KN leads at every context length: by 0.012 with one character
  and by 0.08–0.14 from two on. In total 0.105 nats on the rolling protocol (4.372
  against 4.854) and 0.111 on the fixed window (3.866 against 4.319). So the paper's
  reading holds: the d64/L2 model is a worse six-gram than KN built from the same counts.
  The gap is smaller than the old figures suggested (4.114 against 4.854, 0.166 nats).
- **Against the record.** 4.372 is below every canonical rolling score in the 637
  `result.json` files under `rnd/`: the lowest are 4.497 (a d128/L6 model,
  `rnd/sampled-node-phase-rope`) and 4.511 (d64/L2 minibatch, 16 epochs,
  `rnd/noise-cadence`). The 4.45 attention figure of `rnd/vanilla-attn-torch` has no run
  files left. **Later (2026-12-15):** `rnd/layers-per-depth`'s minibatch-trained d64/L16
  (4.233 and 4.302 rolling, 3.627 and 3.729 fixed) and d128/L4 (4.361 and 4.337, 3.802 and
  3.760) are below both KN figures. No trie-trained model is.
- **The old figure.** `rnd/kn-shakespeare-baseline`'s 4.114 (order 7) is a fourth reading:
  another carve, KenLM's sentence protocol and per-token PPL without the newlines. It lies
  between this record's fixed (3.866) and matched rolling (4.372) figures, and is
  superseded by them for comparisons with canonical runs.

## Run

```sh
KENLM_BIN=<kenlm build>/bin KN_WORK=<scratch dir> CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 \
    nice -n 19 ionice -c 3 python3 rnd/kn-canonical/kn_canonical.py
```

The ARPA files are written to `KN_WORK` and deleted after scoring. The KenLM build in
`tools/kenlm/build` no longer runs: its binaries link Boost 1.91 and the system now has
1.92. This record used a fresh CMake build of the same source with
`-DKENLM_MAX_ORDER=12`, as the old build's cache had.
