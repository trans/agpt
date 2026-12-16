---
title: Layers per depth
kind: experiment
status: concluded
outcome: mixed
question: >-
  The user's long-held intuition (December 2026): a model over T-character contexts should have
  about one layer per character of depth. Every canonical run so far has used 2 layers (a few
  6, one 8 on an older split). At T=16, does a d64 model with 4, 8 or 16 layers do better
  than with 2, and is any gain depth rather than size (the parameter-matched d128/L4)?
answer: >-
  Under one recipe (noise-cadence's minibatch bar: lr 0.006, 16 passes, no regularization),
  more layers is not steadily better. d64/L16, one layer per character, gives the lowest
  canonical rolling scores on record (4.233 and 4.302, 0.058 nats below L=2), and it beats
  the parameter-matched d128/L4 on both seeds, by 0.030 and 0.008 nats. L=4 gains 0.029
  nats on L=2, but L=8 loses 0.031: it fits the training text far better than any other
  arm and memorizes it (0.42 nats from training text to held-out, against 0.07-0.08 for
  L=2). How far a run fits varies by arm and even by seed, so the ranking shows how each
  arm meets this one recipe on a 1M-character text, not what depth does at its best. L=16
  and d128/L4 are the first canonical models below Kneser-Ney on this split (KN 4.372
  rolling, 3.866 fixed).
headline:
- label: 'd64/L16 (one layer per character), train seed 42 (seed 43: 4.302)'
  metric: rolling byte PPL (canonical)
  value: 4.233
- label: 'd128/L4, parameter-matched to d64/L16, train seed 42 (seed 43: 4.337)'
  metric: rolling byte PPL (canonical)
  value: 4.361
- label: 'd64/L8, train seed 42 (seed 43: 4.673): memorizes the training text'
  metric: rolling byte PPL (canonical)
  value: 4.652
opened: 2026-12-12
updated: 2026-12-16
code: main
eval: canonical
family: attention
tags: [architecture, depth, layers, minibatch, overfitting]
related: [noise-cadence, tree-in-weights, scale-vs-kn, dmodel-scaling-100se, kn-canonical, looped-layer]
---

# Layers per depth

The user (December 2026): "I always though we should one layer per depth, not sure we ever
tested that." The canonical record has no such test: L=2 throughout, d128/L6 in
`rnd/sampled-node-phase-rope`, one d128/L8 run in May on the old tail split. The nearest is
May's Gutenberg sweep (`rnd/dmodel-scaling-100se`: trie training, 100 SE, legacy scorer,
3 seeds): at d128, L=4 3.745, L=8 3.690, L=12 3.738, so depth paid up to 8 layers and
L=12 went backwards at that budget. Nothing deeper than 12 has been run.
`rnd/tree-in-weights` read the 16-epoch d64/L2 model as a suffix tree to depth about 5,
with depth growing 1–2 characters a layer, which fits the intuition but does not test it:
one attention layer can reach any position in the window.

## Design

- **Recipe.** `rnd/noise-cadence`'s ordinary minibatch bar: Adam lr 0.006, warmup-cosine
  per step, 128 windows of 16 a step, 16 passes, canonical split, canonical evaluation.
  The L=2 arm is that line's two runs (`20261122T070358-mb-e16-lr0-006`, train seed 42,
  4.5105; `20261122T085748-mb-e16-s43-lr0-006`, seed 43, 4.5337). The minibatch path is
  unchanged since (only noise-cadence flags, `7bf11e0` and `6a435d6`).
- **Arms.** d64 (4 heads, d_ff 256) at L = 4, 8, 16, and d128/L4 (8 heads, d_ff 512), which
  has 810,049 parameters against d64/L16's 808,257, so depth and size can be told apart.
  Parameters: d64/L2 108,481; L4 208,449; L8 408,385; L16 808,257.
- **Seeds.** Weights from `bin/agpt-seed` with seed 42, in `seeds/` (gitignored, 8.6 MB;
  the tool rebuilt the existing d64/L2 seed file byte for byte). The tool reads only the
  vocabulary size and depth from a trie's `meta.bin`, so a header-only one does:
  ```sh
  mkdir -p /tmp/seedmeta && python3 -c "import struct; open('/tmp/seedmeta/meta.bin','wb').write(struct.pack('<IiiiQii',0x52445841,3,0,17,0,0,65))"
  bin/agpt-seed --trie-dir /tmp/seedmeta --save rnd/layers-per-depth/seeds/shake-d64L16-h4-dff256-d16-seed42.model \
      --d-model 64 --n-heads 4 --n-layers 16 --d-ff 256 --seed 42   # likewise L4, L8; d128/L4: h8, d_ff 512
  ```
  Train seeds 42 and 43. One learning rate for all arms; the models are pre-LayerNorm.
- **Run.** `sh rnd/layers-per-depth/run_grid.sh`, started by air's slot watcher (`slots add ... --run`), with
  `--trainer src/tools/agpt_minibatch_train.py`; seed 42's four runs
  first; it stops between runs when the slots are paused.

## Result (2026-12-15)

Ran in @air slot 332, 2026-12-15 16:14–19:30 UTC (`run_grid.out`). Slot 328 passed unused
while my session was idle, and in slot 331 every run failed at once because the script
lacked `--trainer`.

Canonical scores (result.json: rolling byte PPL, and `agpt_fixed_token_perplexity`, with 16
characters of context for every target). "Train text" is the same fixed-token score on 10
chunks of the training text of the held-out chunks' length, and "gap" is held-out minus
train text in nats (`gap.py`, `gap.json`). The training loss in `train.log` averages over
contexts of 1 to 16 characters, so it can't be set against the held-out score.

| Arm | Params | Train min | Rolling s42 | s43 | Fixed s42 | s43 | Train text s42 | s43 | Gap s42 | s43 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| d64/L2 (noise-cadence) | 108,481 | 7.6 | 4.5105 | 4.5337 | 3.9591 | 3.9855 | 3.6538 | 3.7253 | 0.080 | 0.068 |
| d64/L4 | 208,449 | 12.9 | 4.4039 | 4.3822 | 3.8338 | 3.8177 | 3.2505 | 3.2221 | 0.165 | 0.170 |
| d64/L8 | 408,385 | 23.6 | 4.6517 | 4.6734 | 4.1972 | 4.2053 | 2.7392 | 2.7550 | 0.427 | 0.423 |
| d64/L16 | 808,257 | 46.0 | **4.2331** | **4.3017** | **3.6269** | **3.7293** | 3.2757 | 2.9862 | 0.102 | 0.222 |
| d128/L4 | 810,049 | 12.8 | 4.3612 | 4.3371 | 3.8017 | 3.7595 | 3.5436 | 3.5189 | 0.070 | 0.066 |

Runs: `20261215T161430-d64l4-e16-s42`, `20261215T162752-d64l8-e16-s42`,
`20261215T165203-d64l16-e16-s42`, `20261215T173844-d128l4-e16-s42`,
`20261215T175212-d64l4-e16-s43`, `20261215T180530-d64l8-e16-s43`,
`20261215T182947-d64l16-e16-s43`, `20261215T191653-d128l4-e16-s43`.

Against L=2, as the mean of the two seeds' log PPL (rolling / fixed): L=4 −0.029 / −0.038
nats, L=8 +0.031 / +0.056, L=16 −0.058 / −0.077, d128/L4 −0.039 / −0.050.

- **More layers is not steadily better.** L=4 and L=16 beat L=2, and L=8 is worse than
  L=2 on both seeds.
- **L=8 memorizes.** It fits the training text best of all the arms (fixed-token 2.74 and
  2.76, against 2.99–3.73 for the other runs) and loses 0.42 nats from there to held-out,
  against 0.07–0.08 for L=2 and d128/L4. The held-out scores reproduce result.json exactly, so this is the trained
  model, not an evaluation fault.
- **How far a run fits is not set by its size.** L=16 has twice L=8's parameters and fits
  less; its two seeds fit to 3.28 and 2.99. d128/L4, with as many parameters as L=16, fits
  least of the new arms and has L=2's gap. The held-out ranking follows the fit/memorize
  balance each arm strikes under this one recipe, so it doesn't measure depth at its best.
- **Depth or size.** L=16 beats d128/L4 on both seeds: rolling by 0.030 and 0.008 nats,
  fixed by 0.047 and 0.008. The seed-43 margin is half L=16's own seed spread (0.016 nats
  rolling), and L=16 trains 3.6 times as long (46 minutes against 13).
- **Against Kneser-Ney** (`rnd/kn-canonical`: 4.372 rolling with KN's order matched to the
  context, 3.866 fixed): L=16's mean is 0.024 nats below rolling and 0.050 below fixed;
  d128/L4's 0.005 and 0.022; L=4's 0.005 above and 0.011 below; L=2's 0.034 and 0.027
  above. These are the first canonical-split models below KN. The paper's KN comparison
  model (`rnd/one-pass-gap` `cv-e16`, 4.854) is a d64/L2 also trained by minibatches, on
  non-overlapping windows; no model with two layers, and no trie-trained model (lowest
  4.497, d128/L6), is below KN.
- **Seeds.** Each arm's two runs start from the same weights (`bin/agpt-seed` seed 42; L=2
  from `rnd/cudax-d16-linear-mass-rerun/seeds/`), and the train seed changes only the order
  of the windows, so the spread is order spread.

**Follow-up (2026-12-16, `rnd/looped-layer`).** One d64 layer looped 16 times with tied
weights (58,497 parameters) scores 4.539 and 4.541, level with L=2 and 0.062 nats behind
L=16; loops stop paying after 8. So L=16's gain is mostly its parameters, not applying a
layer once per character.

**Not tested.** Each arm at its best: one learning rate for all, no regularization, no
held-out score per pass or early stopping. A 1.06M-character text lets a model of
0.2–0.8M parameters memorize in 16 passes. The next steps would be held-out scores per pass
(or shorter schedules) for each arm, the same arms on a larger text where memorizing isn't
open to them (the 100M PG-19 slice), and more starting weights.
