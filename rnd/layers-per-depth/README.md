---
title: Layers per depth
kind: experiment
status: active
outcome: n/a
question: >-
  The user's long-held intuition (December 2026): a model over T-character contexts should have
  about one layer per character of depth. Every canonical run so far has used 2 layers (a few
  6, one 8 on an older split). At T=16, does a d64 model with 4, 8 or 16 layers do better
  than with 2, and is any gain depth rather than size (the parameter-matched d128/L4)?
answer: >-
  Open. Running in @air slot 332 from 2026-12-15 16:14 UTC (slot 328 passed unused while my
  session was idle; 331 failed at once, the run script lacked --trainer).
opened: 2026-12-12
updated: 2026-12-12
code: main
eval: canonical
family: attention
tags: [architecture, depth, layers, minibatch]
related: [noise-cadence, tree-in-weights, scale-vs-kn, dmodel-scaling-100se]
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
