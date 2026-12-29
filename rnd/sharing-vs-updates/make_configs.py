"""Configs for the noise penalty test's training arms (README, "The noise penalty test").

Random windows in 12,675 steps of b windows (b = 42, 21, 10, 5), one pass's schedule, the
same model, seed weights, Adam and evaluation as one-pass-gap's `mb84` and packed plans. A
plan whose steps carry deff times random's noise should, by McCandlish et al.'s model, train
like random batches of 84 / deff windows with the same steps. These runs give that curve.
Each run sees 12,675 b windows of the 1,059,617 (fresh windows every step, as in one pass).

    python3 rnd/sharing-vs-updates/make_configs.py
"""

from pathlib import Path

D = Path(__file__).resolve().parent
STEPS = 12675
T = 16
GRID = {42: [0.0015, 0.003, 0.006], 21: [0.0015, 0.003, 0.006],
        10: [0.00075, 0.0015, 0.003], 5: [0.00075, 0.0015, 0.003],
        # 2026-12-29: pd=3's steps carry 65-96 times random's step error (step_noise_partitions.json),
        # the noise of about one window a step. b = 10 and 5 had their best score at the highest
        # rate tried, so these go one rate higher.
        2: [0.00075, 0.0015, 0.003, 0.006], 1: [0.00075, 0.0015, 0.003, 0.006]}

CONFIG = """---
description: "sharing-vs-updates, noise penalty test: random windows, {b} a step in 12,675 steps (step_events_file), lr {lr} warmup-cosine per step"
experiment: sharing-vs-updates
run_slug: rb{b}-e1-lr{lr}
corpus:
  path: data/.splits/4fa9aec1db6b3aea/train_corpus.txt
  heldout: data/.splits/4fa9aec1db6b3aea/heldout_corpus.txt
  vocab_source: data/input.txt
model:
  init_file: rnd/cudax-d16-linear-mass-rerun/seeds/shake-d64L2-h4-dff256-d16-seed42.model
train:
  budget:
    unit: epochs
    value: 1
  seed: 42
  quiet: true
  optimizer:
    name: adam
    lr: {lr}
    beta: 0.999
    momentum_beta: 0.9
  lr_schedule:
    name: warmup-cosine
    warmup_epochs: 0
  seq_len: 16
eval:
  split: tail-heldout
  train_sanity: false
  batch_size: 1
  device: cpu
experimental:
  step_events_file: rnd/sharing-vs-updates/steps/b{b}.txt
  device: cuda
"""


def main():
    (D / "steps").mkdir(exist_ok=True)
    (D / "configs").mkdir(exist_ok=True)
    for b, lrs in GRID.items():
        (D / "steps" / f"b{b}.txt").write_text(f"{b * T}\n" * STEPS)
        for lr in lrs:
            (D / "configs" / f"rb{b}-e1-lr{lr}.yml").write_text(CONFIG.format(b=b, lr=lr))
    print(f"wrote {sum(len(v) for v in GRID.values())} configs")


if __name__ == "__main__":
    main()
