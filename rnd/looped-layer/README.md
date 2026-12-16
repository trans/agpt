---
title: Looped layer
kind: experiment
status: concluded
outcome: negative
question: >-
  rnd/layers-per-depth found d64 with 16 layers the best model on record (4.233 and 4.302),
  ahead of the parameter-matched d128/L4. Is that gain from applying a layer once per
  character (computation) or from 16 layers' weights (parameters)? One d64 layer applied
  N times with its weights tied, N = 2, 4, 8, 16, against the untied L=N runs.
answer: >-
  Mostly parameters. One layer looped 2, 4, 8, 16 times gains 0.043, 0.062, 0.068, 0.068
  nats over one layer (rolling 4.654, 4.566, 4.538, 4.540), about half what as many
  separate layers gain (0.072, 0.101 and 0.130 at 2, 4, 16), and nothing past 8 loops.
  Looped 16 times (58,497 parameters) it ties untied L=2 (4.522, 108,481) at six times the
  compute and stays 0.062 nats behind untied L=16. Looped models don't memorize (0.04-0.05
  nats from training text to held-out); their fit to the training text stops improving
  from 4 loops, so one layer's capacity sets the limit. The loop is an iterated update:
  each loop's step is smaller (0.52 to 0.08 of the stream's size) and the prediction
  improves at every loop; with 8 loops the model takes bigger steps to almost the same
  end.
headline:
- label: 'one d64 layer looped 16 times, train seed 42 (seed 43: 4.5406; untied L=16: 4.2331)'
  metric: rolling byte PPL (canonical)
  value: 4.5387
- label: 'looped 8 times, train seed 42 (seed 43: 4.5331)'
  metric: rolling byte PPL (canonical)
  value: 4.5425
- label: 'one layer, no loop, train seed 42 (seed 43: 4.8506)'
  metric: rolling byte PPL (canonical)
  value: 4.8673
opened: 2026-12-16
updated: 2026-12-16
code: main
eval: canonical
family: attention
tags: [architecture, depth, layers, weight-tying, minibatch]
related: [layers-per-depth, tree-in-weights, root-loop, precondition]
---

# Looped layer

The user (2026-12-15), after layers-per-depth: "have we considered tree looping as a
juncture for softmax -- would that make it an update?", a vague notion, left to me to
interpret (2026-12-16: "whatever you think makes the most sense"). I read it as looping one
layer down the context, once per character: the layer is then one update rule applied
again and again, h → f(h), with attention over the whole window at every loop. Nothing on
record ties weights across layers (searched `rnd/`, `notes/`, `todo/`, `docs/` for tied,
looped and shared layers). The recurrence strand (`rnd/tanh-recurrence`,
`rnd/linear-recurrence`, `rnd/rnn-agpt`) loops over positions, not depth.

The other reading, a loop at the trie's seam (leaf back to root, as `rnd/root-loop`) that
passes on the previous segment's softmax as the next one's state, is not run here: the
record's closest tests passed richer summaries across a seam and were null
(`rnd/precondition`: a GRU over the 16 preceding characters, at d64/L2 and d128/L6;
`rnd/cap-recurrence`: the predecessors' hidden state), and a next-character distribution
carries less.

## Design

- **Recipe.** `rnd/layers-per-depth`'s (noise-cadence's minibatch bar): Adam lr 0.006,
  warmup-cosine per step, 128 windows of 16 a step, 16 passes, canonical split and
  evaluation, train seeds 42 and 43.
- **Arms.** d64 (4 heads, d_ff 256), one layer looped N = 2, 4, 8, 16 times with every layer
  tied to layer 0 (`experimental.tie_layers`, new in `src/tools/agpt_minibatch_train.py`):
  58,497 parameters at every N. And untied d64/L1 (58,497 parameters, one pass), the floor.
  The untied L = 2, 4, 8, 16 arms are layers-per-depth's runs (and noise-cadence's for L=2).
- **Weights.** Each looped arm starts from its untied counterpart's seed file, so a pair
  differs only in the tying: `rnd/cudax-d16-linear-mass-rerun/seeds/` for N=2,
  `rnd/layers-per-depth/seeds/` for 4, 8, 16, and `seeds/` here for L1 (gitignored; made
  as layers-per-depth's README shows, `--n-layers 1`). The embedding and layer 0 are the
  same in all of them; the output head, drawn after the layers, differs.
- **Tying.** Every slot of the model's layer list holds layer 0's module, so Adam sees each
  weight once with its gradient summed over the loops. The checkpoint stores N identical
  layers, so conversion and evaluation are unchanged. Smoke test (CPU, 20,000 characters,
  one pass, N=4): 58,497 parameters reported, the four stored layers identical, layer 0
  moved from its initial weights.
- **Run.** `sh rnd/looped-layer/run_grid.sh` in an @air slot; seed 42's five runs first.
  About 3.3 hours: a looped arm costs what its untied counterpart did (L16 46 minutes).

## Reading the result

- Looped N close to untied L=N: the gain is from computation per character, and 58k
  parameters suffice.
- Looped N close to L1 or L2 at every N: the gain needs separate weights per layer.
- Also watch the training-text gap (`rnd/layers-per-depth/gap.py`): untied L=8 memorized;
  a looped model has a seventh of its parameters.

## Result (2026-12-16)

Ran in @air slot 337, 2026-12-16 15:16–18:25 UTC (`run_grid.out`). Canonical scores
(result.json), with the training-text score and gap from `gap.py` (copied from
layers-per-depth; `gap.json`) as layers-per-depth defines them. The untied columns are
layers-per-depth's runs (L=2: noise-cadence's).

| N | Train min | Rolling s42 | s43 | Fixed s42 | s43 | Train text s42 | s43 | Gap s42 | s43 | Untied L=N rolling |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 (L1) | 4.4 | 4.8673 | 4.8506 | 4.3528 | 4.3312 | 4.2423 | 4.2231 | 0.026 | 0.025 | (same) |
| 2 | 7.2 | 4.6678 | 4.6402 | 4.1107 | 4.0931 | 3.9236 | 3.9186 | 0.047 | 0.044 | 4.5105, 4.5337 |
| 4 | 12.5 | 4.5664 | 4.5647 | 3.9916 | 3.9956 | 3.7891 | 3.8140 | 0.052 | 0.047 | 4.4039, 4.3822 |
| 8 | 22.9 | 4.5425 | 4.5331 | 3.9689 | 3.9589 | 3.7988 | 3.7752 | 0.044 | 0.048 | 4.6517, 4.6734 |
| 16 | 44.6 | 4.5387 | 4.5406 | 3.9611 | 3.9635 | 3.8100 | 3.7922 | 0.039 | 0.044 | 4.2331, 4.3017 |

Runs: `20261216T151615-d64l1-e16-s42`, `20261216T152059-d64t2-e16-s42`,
`20261216T152833-d64t4-e16-s42`, `20261216T154133-d64t8-e16-s42`,
`20261216T160510-d64t16-e16-s42`, and the same five for seed 43 (`20261216T165026`,
`165506`, `170234`, `171530`, `173856`). The saved looped checkpoints hold identical
layers (checked for N=16, seed 43) and report 58,497 parameters.

As the mean of the two seeds' log PPL (rolling / fixed), in nats:

| N | Looped vs L1 | Untied L=N vs L1 | Looped vs untied L=N |
|---|---:|---:|---:|
| 2 | −0.043 / −0.057 | −0.072 | +0.029 / +0.032 |
| 4 | −0.062 / −0.084 | −0.101 | +0.039 / +0.043 |
| 8 | −0.068 / −0.091 | −0.041 (memorizes) | −0.027 / −0.058 |
| 16 | −0.068 / −0.092 | −0.130 | +0.062 / +0.075 |

- **Looping pays about half, and only to 8 loops.** At 2, 4 and 16 the loops give 60%, 62%
  and 52% of the rolling gain the separate layers give. From 8 loops to 16 nothing changes
  (4.538 and 4.540). Looped 16 times, the model ties untied L=2 (+0.004 nats) with about
  half its parameters and six times its compute.
- **One layer's capacity is the limit, not memorizing.** The looped models' gap from
  training text to held-out is 0.04–0.05 nats (untied L=2 0.07–0.08, untied L=8 0.42), and
  their training-text score stops improving from 4 loops (3.78–3.81). Looped 8 times, the
  model beats untied L=8, which memorized.
- **The loop is an iterated update** (`loop_probe.py`, `loop_probe.json`). Tapping the
  stream after each loop and decoding it with the final LayerNorm and head: the relative
  step |x_k − x_(k−1)| / |x_(k−1)| falls at every loop (0.52 at loop 2, 0.32 at 4, 0.16
  at 8, 0.08 at 16), and the decoded prediction improves at every loop (fixed-token PPL
  128, 28, 6.9, 4.33 at loops 2, 4, 8, 12; 3.96 at 16; seed 42, seed 43 within 5% from loop 2). It
  does not settle early: the model is tuned to finish at its last loop. Looped 8 times it
  takes larger steps (0.63 at loop 2, 0.17 at 8) to nearly the same end (3.969 against
  3.961). Untied L=16 is unlike this: its decoded prediction is poor until the last layer
  (7.22 after layer 15, 3.63 after 16, the last layer's step 1.25 of the stream). The head
  is trained on the last tap only, so the early taps' scores are what that decoder makes
  of them, not all the stream holds.

**For the user's question:** a looped layer is an update, applied once per character and
refining the prediction each time, but at this size the update itself is the bottleneck:
16 applications of one layer do what two separate layers do.

