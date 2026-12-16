---
title: Looped layer
kind: experiment
status: active
outcome: n/a
question: >-
  rnd/layers-per-depth found d64 with 16 layers the best model on record (4.233 and 4.302),
  ahead of the parameter-matched d128/L4. Is that gain from applying a layer once per
  character (computation) or from 16 layers' weights (parameters)? One d64 layer applied
  N times with its weights tied, N = 2, 4, 8, 16, against the untied L=N runs.
answer: >-
  Open. Configs and run script ready; to run in an @air slot.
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
