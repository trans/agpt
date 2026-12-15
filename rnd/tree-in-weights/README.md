---
title: Where the model keeps the suffix tree
kind: diagnostic
status: concluded
outcome: positive
question: >-
  The user (2026-11-29): we have a tree of next-character distributions and want the model to
  learn it. How is the model organized to represent that tree, and how do the embedding and
  the weights encode it? Three checks on the d64/L2 Tiny Shakespeare model: is the bigram on
  the embedding's direct path, which suffix depth does each layer's residual stream read as,
  and do contexts that share a suffix get closer representations than contexts that share a
  prefix?
answer: >-
  The trained model is organized along the suffix tree, to a depth of about five characters.
  Its prediction at the end of a 16-character window depends on the last five or six
  characters only: replacing the character 4 back changes it by 0.083 nats, 5 back by 0.017,
  6 or more back by at most 0.004 (16 epochs). Two windows that share their last 5 characters
  have nearly the same final representation (cosine distance 0.005, against 0.845 for random
  pairs) and prediction (Jensen-Shannon 0.004 against 0.534). Two that share their first 12
  are nearly as far apart as random pairs (0.796). The depth grows layer by layer: read
  through the output head, the stream after layer 1 matches depth 1-2 of the tree best, after
  layer 2's attention depth 3, the output depth 4 (KL 0.107 nats, small-sample corrected).
  The embedding does not hold the bigram: decoded alone, and as its own share of the output
  logits, it is worse than the unigram. Layers 1 and 2 build even the one-character
  prediction (98.5% of the bigram's information on one-character contexts).
headline:
- label: final representation, windows sharing their last 5 characters (random pairs 0.845)
  metric: mean cosine distance, 16-epoch model
  value: 0.005
- label: change in the prediction when the character 5 back is replaced
  metric: mean KL, nats, 16-epoch model
  value: 0.017
opened: 2026-11-29
updated: 2026-12-15
code: main
eval: none
family: attention
tags: [interpretability, suffix-tree, logit-lens, embedding, representation]
related: [sharing-vs-updates, context-tree-orientation, one-pass-gap]
---

# Where the model keeps the suffix tree

The user asked (2026-11-29) how the model represents the tree of next-character
distributions it is trained to learn. The expectation was: a causal model computes along
the prefix tree but predicts along the suffix tree, because the next character depends
mostly on the newest ones. `probe.py` checks three things (CPU, 1.6 GB, a minute;
`probe.json`).

The model is d=64, 2 layers, 4 heads, d_ff=256, RoPE, pre-LayerNorm, untied output head,
108,481 parameters. The weights are one-pass-gap's seed and its conventional runs after 1,
4 and 16 epochs (rolling byte PPL 6.94, 5.48, 4.85). The tree is the canonical Tiny
Shakespeare split's training text.

## (a) The direct path

The bigram's information over the unigram is KL(bigram || unigram) = 0.861 nats a
character. The share of it that a predictor carries is 1 − KL(bigram || predictor) / 0.861,
weighted by character frequency:

| Weights | Embedding through the final LN and head | Embedding's own logits, LN frozen | Layer 1's | Layer 2's | Full model, one-character contexts |
|---|---:|---:|---:|---:|---:|
| seed | −1.99 | −1.00 | −1.28 | −1.48 | −1.67 |
| 1 epoch | −2.34 | −0.82 | 0.50 | −0.18 | 0.898 |
| 4 epochs | −3.46 | −0.78 | 0.43 | 0.02 | 0.967 |
| 16 epochs | −5.41 | −0.88 | 0.29 | 0.39 | 0.985 |

The frozen-LN columns are each component's own contribution to the final logits on
one-character contexts: the final LayerNorm's mean and scale are taken from the full
residual, which makes the logits a sum over components. The embedding is an input code for
layer 1, not a next-character distribution: neither way of reading it beats the unigram.
The two layers share the bigram between them. With 65 characters and 64 dimensions the
direct path could hold the whole bigram table, but training does not put it there.

## (b) Which depth each layer reads as

The residual at the last position of 16-character training windows, decoded through the
final LayerNorm and head. Each entry is the mean KL(p_k || q) to the tree's depth-k
distribution, the next character after the last k characters. The windows are the 6,429
of 20,000 whose 6-character suffix occurs at least 30 times. The small-sample
(Miller–Madow) bias (m − 1)/(2n) of the empirical p_k has been subtracted (0.001 at depth
1, 0.043 at depth 6). 16 epochs:

| Tap | k=0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| embedding | 5.42 | 5.75 | 6.29 | 6.62 | 6.78 | 6.90 | 6.94 |
| layer 1, after attention | 4.02 | **2.08** | 2.15 | 2.39 | 2.55 | 2.65 | 2.70 |
| layer 1 | 3.29 | **1.42** | 1.43 | 1.62 | 1.77 | 1.88 | 1.93 |
| layer 2, after attention | 3.81 | 2.05 | 1.37 | **1.25** | 1.31 | 1.38 | 1.42 |
| output | 4.91 | 2.60 | 1.09 | 0.278 | **0.107** | 0.123 | 0.161 |

The best-matching depth grows through the layers: 1–2 after layer 1, 3 after layer 2's
attention, 4 at the output. With training the output's best depth moves from 3 (1 epoch,
0.275) to 4 (4 epochs, 0.157; 16 epochs, 0.107). A logit lens decodes intermediate layers
with a head tuned for the last one, so the intermediate rows' sizes overstate their error.
Their minima are the reading.

**Reach.** For each offset j (j = 0 is the newest character), the mean KL between the
output and the output with the character j back replaced by a unigram draw (4,000 windows):

| Weights | j=0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8–15 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| seed | 0.732 | 0.078 | 0.080 | 0.079 | 0.080 | 0.085 | 0.084 | 0.085 | 0.087–0.214 |
| 1 epoch | 3.018 | 1.107 | 0.374 | 0.082 | 0.029 | 0.007 | 0.006 | 0.003 | ≤ 0.007 |
| 4 epochs | 3.951 | 1.806 | 0.757 | 0.193 | 0.052 | 0.009 | 0.004 | 0.002 | ≤ 0.002 |
| 16 epochs | 4.845 | 2.430 | 1.152 | 0.375 | 0.083 | 0.017 | 0.004 | 0.002 | ≤ 0.002 |

The untrained model is spread over the whole window, leaning on the oldest characters. The
trained one reads the last five or six characters and almost nothing before them. Its reach
extends a little with training. This fits one-pass-gap's finding that held-out loss is flat
from 5 to 16 characters of context.

## (c) Suffix against prefix

Pairs of training windows that share exactly their last k characters, against pairs that
share exactly their first k. The table gives the cosine distance of the final residual
(after the final LayerNorm) at the last position, and the Jensen-Shannon divergence of the
predictions (3,000 pairs each). Random pairs: 0.845 and 0.534. 16 epochs:

| Shared | k=1 | 2 | 3 | 4 | 5 | 6 | 8 | 12 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| last k, cosine | 0.473 | 0.234 | 0.069 | 0.018 | 0.005 | 0.002 | 0.001 | 0.001 |
| first k, cosine | 0.834 | 0.834 | 0.836 | 0.830 | 0.833 | 0.830 | 0.822 | 0.796 |
| last k, JS | 0.372 | 0.215 | 0.072 | 0.017 | 0.004 | 0.001 | 0.001 | 0.000 |
| first k, JS | 0.532 | 0.527 | 0.533 | 0.523 | 0.527 | 0.528 | 0.521 | 0.513 |

The representation is the suffix-tree node: windows with the same last 5 characters are
nearly identical, and sharing the first 12 counts for almost nothing. The untrained model
already leans this way, but weakly (last 4: 0.434, first 4: 0.506, random 0.612).

## Reading

- **The model learns the suffix tree to depth five or six and stops there.** Its state at a
  position is close to a function of the last five or six characters. In effect it is a smoothed
  six-gram model of the training text, whose smoothing comes from how it codes characters.
- **The embedding is an input code, not part of the tree.** Each layer extends the suffix by
  a character or two, as attention fetching older characters would.
- **The prefix tree organizes the computation only.** Windows that share a long prefix get
  no closer in representation. The prefix trie's sharing (what AGPT exploits) and the
  model's representation (the suffix tree) are orthogonal.
- **Against Kneser–Ney.** First read from `rnd/kn-shakespeare-baseline` (4.114 at order
  7, another carve and KenLM's sentence protocol). Remeasured on the canonical split with
  every byte scored as lm-eval scores the model (`rnd/kn-canonical`, 2026-12-02): KN with
  its order matched to the context scores 4.372 on the rolling protocol against this
  model's 4.854, and order 7 with 16 characters of context 3.866 against 4.319, so KN
  leads by 0.10–0.11 nats, and at every context length. (One KN model on the rolling
  protocol scores 4.97, behind the model, because truncated contexts fall to its
  continuation-count lower orders.) So the small model is a worse smoothed six-gram than
  Kneser–Ney built from the same counts. No AGPT model on record beats a properly built KN:
  on the canonical protocol no trie-trained run reaches KN's 4.372 (lowest 4.497, d128/L6),
  though deeper minibatch-trained ones now do (`rnd/layers-per-depth`, 2026-12-15: d64/L16
  4.233 and 4.302, d128/L4 4.361 and 4.337, one recipe, 16 passes), and the May
  Gutenberg "win" (`rnd/scale-vs-kn`, L=6 3.75 against nltk's KN order 6 3.96) was against
  nltk's single 0.1 discount; KenLM scores 3.466 at order 8 on the same positions, ahead of
  the best Gutenberg model on record (d128/L8, 3.627, `rnd/dmodel-scaling-100se`) by 0.045
  nats (2026-12-12). Mobius beat KN on PG-19 with evidence from past the character n-gram
  (unit orders: 1.9300 against 1.9647 bits/char at 50M, mobius `4e454b0`): its gain over
  the tree's own smoothing came with longer reach.
