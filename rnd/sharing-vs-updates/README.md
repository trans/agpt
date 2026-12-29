---
title: Sharing against update count, as formulas
kind: diagnostic
status: concluded
outcome: positive
question: >-
  The user (2026-11-29, via @air): "see if it can figure out how updates count correlates to
  gradient sharing mathematically -- they are opposed." What is the trade-off between the
  number of updates a pass makes and how much of the trie's gradient sharing its steps keep,
  stated as formulas rather than read off runs?
answer: >-
  Yes, they are opposed, in two places. (1) Counting, exact: with S steps a pass, a context
  seen N(v) times can share only within a step, so every plan keeps at least
  sum_v max(N(v) - S, 0) of the trie's saving and random batches keep
  sum_v [N(v) - S(1 - (1 - 1/S)^N(v))] (air's formula). The latter predicts one-pass-gap's
  simulated plan costs to 0.1% (15.974M positions against 15.98M at 12,675 steps; 14.886M
  against 14.89M; 12.721M against 12.72M). Each extra update per pass gives up about one
  shared evaluation for every context seen more than S times (the slope is the expected
  number of contexts one step holds twice or more). On Tiny Shakespeare at T=16 the floor is
  46% of the saving at 65 steps, 21% at 1,463 and 8.5% at 12,675, where only 31 contexts are
  seen more than S times. (2) Step quality, a bound: sharing above the floor needs a
  context's occurrences in fewer steps than random gives them, and that raises the step
  noise. Under one stated assumption, a context kept in D steps adds at least
  N^2 (1/D - 1/S) to the pass's noise energy, against about N for random placement, so
  keeping it whole multiplies its share by about N; each extra shared copy costs the square
  of the copies per step. Measured (the noise penalty test, slot 250): the packed plans'
  steps carry 2.4-7.5, 3.5-17 and 5.0-37 times random batches' noise when they keep 65%, 88%
  and 97% of the sharing, falling as training goes on. Each plan's one-pass score (5.39,
  5.86, 6.34) matches random batches of 14.8, 6.7 and 3.8 windows a step against 84, an
  implied multiplier of 5.7, 12.5 and 22, inside the range measured over the weights a pass
  goes through. So noise accounts for what grouping costs. One pass of random batches keeps
  improving with updates up to between 1,463 and 8,279 steps a pass (5.18 to 4.83), where
  random batches keep 26% to 15% of the saving, 12% to 7% fewer positions. (3) Corpus
  size: the full trie's saving grows with the log of the corpus (46% to 63% at T=16 from 1M
  to 30M characters of PG-19), but at a fixed batch size what steps keep does not move
  (6.3%, 12.8%, 18.8% at 84, 724, 4,096 windows a step), since it depends on how often a
  context recurs within one batch, not within the corpus.
headline:
- label: noise multiplier implied by the 65%-sharing plan's one-pass score (measured 5.3 at 1-epoch weights)
  metric: step-gradient noise against random batches of the same size
  value: 5.7
- label: trie positions a pass, random batches of 12,675 steps, formula (measured 15.98M)
  metric: millions of positions, Tiny Shakespeare T=16 every start
  value: 15.974
- label: share of the trie's saving every plan must keep at 12,675 steps (the floor)
  metric: fraction of the full trie's saving
  value: 0.0851
opened: 2026-11-29
updated: 2026-12-29
code: main
eval: canonical
family: attention
tags: [sharing, update-count, trie, noise-scale, batch-size, theory]
related: [one-pass-gap, noise-cadence, trie-growth]
---

# Sharing against update count, as formulas

The user asked (2026-11-29, through @air, `.ai/mail/received/20261129-020248Z-@air--*`)
for the relation between how many updates a pass makes and how much of the trie's
gradient sharing the steps keep: "they are opposed." This is the derivation, checked on the
CPU against what `rnd/one-pass-gap` measured. The counting part is exact. The cost part is
a bound under one stated assumption; the noise penalty test (below, slot 250) measures it
and checks it against twelve one-pass runs.

`sharing.py` computes every number below from the corpus (`sharing.json`; CPU, 0.4 GB, a
few seconds). The corpus is one-pass-gap's: the canonical Tiny Shakespeare split's
training text, every window start, T = 16.

## Notation

- W windows a pass (1,059,617), each with T = 16 events (predictions), so P = W·T =
  16,953,872 events.
- A context v is a window prefix of length 1–16. N(v) is the number of windows that start
  with it. There are V = 8,902,737 distinct contexts and sum_v N(v) = P.
- A trie trainer computes each context once per step that holds it. If a plan's S steps
  hold v in D(v) of them, the pass computes C = sum_v D(v) positions.
- The sharing kept is sigma = P - C = sum_v (N(v) - D(v)). The full trie (one step) keeps
  P - V = 8,051,135. "Sharing kept" below is sigma / (P - V), as in one-pass-gap.
- F(n) = the number of contexts with N(v) >= n (the count spectrum).

## 1. Random batches: air's formula, checked

W windows are cut at random into S equal steps of B = W/S. The chance that none of v's
N(v) windows lands in a given step is (1 - 1/S)^N(v), close to e^(-N/S). So

    E D(v) = S (1 - (1 - 1/S)^N(v)),    E C(S) = sum_v S (1 - (1 - 1/S)^N(v)).

This is @air's formula. One-pass-gap measured C by building the plans and counting
(`trie_plan.plan_cost`). The formula, from the counts alone:

| Steps a pass S | Windows a step | Formula | Measured (one-pass-gap) | Sharing kept |
|---:|---:|---:|---:|---:|
| 65 | 16,302 | 12.721M | 12.72M | 52.6% |
| 1,463 | 724 | 14.886M | 14.89M | 25.7% |
| 12,675 | 84 | 15.974M | 15.98M | 12.2% |

## 2. The floor, and the exact sense of "opposed"

**Correction (2026-12-17).** The floor is the least any plan keeps, not what plans can keep,
so it does not make sharing and update count opposed for every plan. Partitions keep nearly
all of the sharing at many steps: v2's own unit logs (`rnd/one-pass-gap/v2_units/`, epoch 1)
give 8,902,887 positions at pd=1 (every distinct context once, all of the sharing, 65
steps) and 8,926,709 at pd=3 (99.7%, 12,675 steps; the 23,822 extra positions are the
ancestors each unit carries). The opposition holds for random batches (section 1) and,
more generally, at a fixed step quality. Keeping sharing as steps are added costs step
noise (section 3), not computation. The paper (`docs/paper-final.md` §4.2) now says so.
The random-batch formula treats placement as independent. For equal batches drawn without
replacement the exact form is E D(v) = S [1 - C(W - N, B) / C(W, B)]. On this corpus it
differs by at most 2,983 positions (0.02%) up to 12,675 steps a pass, and by 0.07% at
65,000.

A context can be computed in at most min(N(v), S) steps: it has no more than N(v)
occurrences to spread, and there are only S steps. So **every** plan with S steps keeps
at least

    sigma_floor(S) = sum_v max(N(v) - S, 0) = sum_{n > S} F(n),

the area under the count spectrum above S. Going from S to S+1 steps lowers the floor by
F(S+1), the number of contexts seen more than S times. Random batches fall at nearly the
same rate:

    d sigma_rand / dS = - sum_v Pr[Poisson(N(v)/S) >= 2],

the expected number of contexts that one step holds twice or more. Adding a step to the
pass gives up one step's worth of duplicates.

| S | Floor kept | Random kept | Contexts seen > S times | Random slope (positions per added step) |
|---:|---:|---:|---:|---:|
| 65 | 46.1% | 52.6% | 13,040 | 12,854 |
| 518 | 28.2% | 33.5% | 1,067 | 1,229 |
| 1,463 | 21.2% | 25.7% | 371 | 388 |
| 8,279 | 10.7% | 14.5% | 51 | 56 |
| 12,675 | 8.5% | 12.2% | 31 | 34 |
| 65,000 | 1.5% | 4.8% | 2 | 4 |

Random batches sit 4–7 points above the floor, from chance clumps of rarer contexts. Most
of what they keep comes from the few contexts seen more than S times: 91% of it at 65
steps and 77% at 12,675. This makes the 2026-11-15 reading exact ("sharing needs a
context's occurrences in one step, which with S steps a pass mostly happens for contexts
with N(v) > S"). The count spectrum falls steeply, so the loss per added update is large
at small S and small at large S. Where the saving sits in depth (`saving_by_depth`):
depths 1–4 hold 13% each, depth 8 6%, depth 12 1.4%, depth 16 0.4%.

## 3. Sharing above the floor costs step noise (a bound)

To keep more than the floor at a given S, a plan must put a context's occurrences in fewer
steps than min(N(v), S): it has to clump them. Here is what clumping does to a step.

Write each event's gradient at the current weights as g_i = G + u_v + e_i. G is the full
gradient, u_v the mean of (g - G) over context v's events (the part every occurrence of v
shares), and e_i the rest (mostly the target's part). With k_s(v) copies of v in step s of
B events, the step's error from the shared parts is

    (1/B) sum_v (k_s(v) - N(v)/S) u_v        (since sum_v N(v) u_v = 0).

**Assumption A:** the u_v of distinct contexts are uncorrelated. Under it, the pass's noise
energy from the shared parts is (1/B^2) sum_v |u_v|^2 Q(v), where Q(v) is the dispersion of
v's copies over the steps:

    Q(v) = sum_s (k_s(v) - N(v)/S)^2.

- **Random placement:** E Q(v) = N(v)(1 - 1/S).
- **Any plan that holds v in D(v) steps:** by Cauchy-Schwarz, sum_s k_s^2 >= N^2 / D, so

      Q(v) >= N(v)^2 (1/D(v) - 1/S),    with D(v) = N(v) - sigma(v).

- **The bound is convex in the sharing kept at v.** Its marginal cost is
  (N(v)/D(v))^2, the square of the copies per occupied step.
- **Spreading a frequent context evenly** (D = S, N/S copies a step) gives Q = 0, below
  random. A rare context with one copy per step has Q = N(1 - N/S), about random's. So
  the floor costs no noise beyond random's.
- **Keeping a context seen N <= S times in one step** gives Q >= N^2 (1 - 1/S), N times
  random's.

How much of the saving lies above the floor, and what keeping it costs with every context
weighted equally (`noise_factor_keeping_them_whole` = sum N^2 / sum N over contexts seen
at most S times; illustrative, since the real weights |u_v|^2 are not measured):

| S | Saving held by contexts seen <= S times | Factor on their noise if each is kept whole |
|---:|---:|---:|
| 65 | 43.6% | 5.7 |
| 1,463 | 72.0% | 63.5 |
| 12,675 | 86.6% | 425 |

Grouping by context leaves the target part e_i mostly as random placement has it, so the
step's noise multiplier is deff = (1 - r) + r · deff_ctx. Here r is the shared parts'
share of a random batch's noise, and it is not measured. Assumption A errs in grouping's
favour for prefix pieces: a piece holds a context and its extensions, whose shared parts
are positively correlated, so the true cost is higher than the bound.

## 4. What a step is worth

McCandlish et al. (2018, "An Empirical Model of Large-Batch Training") give the best
SGD step's loss reduction at batch B as dL_max / (1 + B_noise / B). Here
B_noise ~ tr(Sigma) / |G|^2 per window, the gradient noise scale. A plan whose steps carry
deff times a random batch's noise has steps worth dL_max / (1 + deff · B_noise / B). With S
equal steps a pass (B = W/S):

    progress per pass = S · dL_max / (1 + deff · B_noise · S / W).

- **Random batches (deff = 1):** progress grows about linearly in S while
  S << W / B_noise, then levels off at W · dL_max / B_noise. The knee is S* = W / B_noise.
- **Grouped plans:** past S* / deff, a pass's progress is divided by deff. Above the knee,
  update count no longer helps and step quality is everything.

**The noise scale is not pinned down here, so the knee is read off the runs.** The
noise-cadence log's n · (noise/signal)^2 (run `f0-t4-b136-lr0-006`, median per step by
tenth of the run, `cadence_noise_scale`) gave 250 to 3,756 windows. Those values come from
that run's own trajectory, logged only on steps that passed its test. The noise penalty
test measured tr(Sigma)/|G|^2 at fixed weights: 13 windows at the seed, then 5,633, 29,834
and 123,813 at the conventional runs' last weights after 1, 4 and 16 epochs. Those weights
end a cosine schedule, where the full gradient is smallest, so they overstate the scale
during training. And tr(Sigma)/|G|^2 equals McCandlish et al.'s B_noise only when the
Hessian is a multiple of the identity. An earlier version of this section put the knee
at 300–4,200 steps a pass from the cadence figures; that was not justified. The runs
place it between 1,463 and 8,279 steps a pass for one pass: random batches score 12.56
at 65 steps, 5.18 at 1,463 and 4.83 at both 8,279 (128 windows a step) and 12,615
(`mb84`).

## 5. Corpus size

The user (2026-11-29): Tiny Shakespeare is small, and a bigger corpus fills the tree out
much better (doping a small tree with a big corpus's counts does too). The tree grows as the
log of the corpus, so even a massive one gives out between T=24 and T=32. `corpus_size.py`
measures it on the first 1M, 3M, 10M and 30M characters of PG-19's 100M training text,
every window start, depths 1–32 (`corpus_size.json`; CPU, 1.5 GB). Shares of the W·T
events:

| Text | Full trie T=16 | T=24 | T=32 | Random batches, T=16: 84 / 724 / 4,096 windows a step | T=32 | Windows whose first 12 / 16 / 24 chars recur |
|---|---:|---:|---:|---:|---:|---:|
| Tiny Shakespeare (1.06M) | 47.5% | 32.0% | 24.1% | 5.8 / 12.2 / 18.6% | 2.9 / 6.1 / 9.3% | 16 / 5 / 1% |
| PG-19, 1M | 46.3% | 31.2% | 23.5% | 6.3 / 12.6 / 18.7% | 3.2 / 6.3 / 9.4% | 16 / 4 / 1% |
| PG-19, 3M | 51.8% | 35.2% | 26.6% | 6.3 / 12.7 / 18.8% | 3.2 / 6.4 / 9.5% | 23 / 6 / 2% |
| PG-19, 10M | 57.8% | 39.2% | 29.6% | 6.4 / 12.8 / 18.9% | 3.2 / 6.4 / 9.5% | 33 / 9 / 1% |
| PG-19, 30M | 63.3% | 43.4% | 32.8% | 6.3 / 12.8 / 18.8% | 3.2 / 6.4 / 9.4% | 44 / 15 / 2% |

- **The full trie grows with the log of the corpus,** about 5.5 points at T=16 for each
  tripling. The depth at which windows stop recurring moves out slowly: a window's first 12
  characters recur elsewhere for 16% of windows at 1M and 44% at 30M, its first 24 for
  1–2% throughout.
- **At a fixed batch size the sharing steps keep does not grow.** Random batches keep the
  same share from 1M to 30M, and so does the floor (about 4.5%, 10.7%, 16.4% at T=16). With W
  windows, N(v) = p_v W and S = W/B both scale with W, so
  random keeps (1/(B T)) sum_v [p_v B - 1 + e^(-p_v B)] and the floor
  (1/T) sum_v max(p_v - 1/B, 0): no W. A context shares within a step only if one batch is
  likely to hold two copies, p_v B >~ 1. The depth a step shares to grows with the log of
  the batch, as the trie's depth grows with the log of the corpus.
- **So corpus size raises the ceiling, the one-step-a-pass full trie, and the batch sets
  what training gets.** The batch that trains well is the noise scale, which the model and
  its loss set, not the corpus.
- **Doped counts are a different sharing.** A doped node's target pools the next-character
  counts of all its occurrences in the big corpus: the target noise is averaged inside the
  context, which does not need the occurrences in one step, so it is not opposed to update
  count. That is where the doped tree's gains came from (`refined-trie-counts`, +0.054
  nats). Using the big counts as compute sharing, one evaluation weighted for all of a
  node's occurrences, is the most clumped plan there is; weighting by them was tested
  (2026-11-19) and did not help.
- **Longer windows** (2026-11-30, `depth_t128.py`, `depth_t128.json`; the same counting to
  depth 128 on Tiny Shakespeare, CPU, under 100 MB). The full trie saves 47.5%, 24.1%,
  12.0% and 6.0% of the positions at T = 16, 32, 64 and 128. Random batches of 84 windows
  save 5.8%, 2.9%, 1.4% and 0.7%; batches of 4,096 save 18.6%, 9.3%, 4.7% and 2.3%. The
  positions saved stop growing past about 16 characters, so the share falls as 1/T.

## Together

- **Counting:** the sharing a plan keeps without grouping falls with the update count, by
  about F(S) per added step. Random batches keep 52.6% at 65 steps, 25.7% at 1,463 and
  12.2% at 12,675, which is 25%, 12% and 6% fewer positions than without a trie.
- **Step worth:** one pass keeps improving with updates up to between 1,463 and 8,279
  steps a pass. There random batches keep 26% to 15% of the saving at no cost, 12% to 7%
  fewer positions.
- **Grouping:** past the knee, sharing above the floor is bought with clumping, whose noise
  grows as the square of the copies per step, and deff divides the pass's progress. The
  most the trie could save in a pass is (P - V)/P = 47% of the positions. Against random
  batches through the same trie, grouping pays only while deff < C_random / C_plan. At
  12,675 steps, keeping 65% of the saving computes 11.71M positions against random's
  15.97M, so it pays only if deff < 1.36. The packed plans (65%, 88%, 97% kept at 12,675 steps: 5.39, 5.86,
  6.34 against 4.83) did not stay under that (one-pass-gap: "no point on the curve
  pays"). Their measured multipliers are 2.4–37 (below), and their scores match random
  batches with that much less data a step.

## The noise penalty test (slot 250, 2026-11-29)

The user asked for it (2026-11-29). Section 3's bound has an unmeasured constant, so this
measures deff directly and asks whether it alone explains the packed-plan curve. Slot 250
(22:25–23:00 UTC, code `020a04d`), `run_noise.sh`, output `run_noise.out`.

- **`step_noise.py`** computes every step's gradient over one pass at fixed weights, for
  random windows (`mb84`'s first pass) and the packed plans `tq84`, `tq335` and `tq1338`
  (the trainer's own first-pass packing). It reports the per-event noise energy
  (1/S) sum_s E_s |g_s - G|^2, deff against random, and tr(Sigma)/|G|^2 in windows
  (`step_noise.json`). Weight points: the seed, and one-pass-gap's conventional runs after
  1, 4 and 16 epochs (rolling 6.94, 5.48, 4.85). Its `step_worth_vs_random` field applies
  McCandlish's formula with tr(Sigma)/|G|^2, which section 4 shows overstates the scale;
  it is not used.
- **Training arms** (`make_configs.py`, `configs/`): random windows, b a step in 12,675
  steps, b = 42, 21, 10, 5, three rates each. A step with deff times the noise of B windows
  has the second moments of a random batch of B/deff windows, so a plan should train like
  random batches of 84/deff windows with the same steps. This reading does not use the
  noise scale.
- **Checked:** on the CPU first (a 20,000-character slice: the shortcut for the noise
  energy matched a direct two-pass computation). In the slot, the full gradient agrees
  across plans to 2.2e-4 or better and every plan has the same loss at each point.

**Noise multiplier deff** of each packed plan against random batches of the same size:

| Weights (rolling PPL) | Training loss | `tq84` (65% kept) | `tq335` (88%) | `tq1338` (97%) | tr(Sigma)/\|G\|^2, windows |
|---|---:|---:|---:|---:|---:|
| seed | 4.684 | 7.50 | 17.4 | 36.9 | 13 |
| 1 epoch (6.94) | 1.927 | 5.27 | 9.50 | 15.2 | 5,633 |
| 4 epochs (5.48) | 1.685 | 3.31 | 5.30 | 8.06 | 29,834 |
| 16 epochs (4.85) | 1.557 | 2.36 | 3.51 | 5.02 | 123,813 |

**Random windows, b a step, 12,675 steps**, best rolling byte PPL (rate; * the grid's
highest):

| b | 84 (`mb84`, 12,615 steps) | 42 | 21 | 10 | 5 |
|---|---:|---:|---:|---:|---:|
| best | 4.827 (0.006) | 4.997 (0.006*) | 5.253 (0.003) | 5.534 (0.003*) | 6.107 (0.003*) |

**Each packed plan read as an equivalent batch** (linear in log b; `tq1338` extrapolated
below b = 5 with the 5–10 slope):

| Plan | One-pass score | Equivalent b | Implied deff = 84/b | Measured: seed / 1 epoch / 4 epochs |
|---|---:|---:|---:|---:|
| `tq84` | 5.387 | 14.8 | 5.7 | 7.5 / 5.3 / 3.3 |
| `tq335` | 5.864 | 6.7 | 12.5 | 17.4 / 9.5 / 5.3 |
| `tq1338` | 6.341 | 3.8 | 22 | 36.9 / 15.2 / 8.1 |

- **Grouping's cost is noise.** Each plan scores like random batches with 1/deff of the
  data a step. Its implied deff lies inside the range measured over the weights its pass
  goes through: the packed runs end at 5.39–6.34, between the 4- and 1-epoch weights.
  The order matches at every weight point. No second cost of grouping is needed to explain
  the curve.
- **deff falls as training goes on** (7.5 to 2.4 for `tq84`): grouping costs most early.
  Even at the 16-epoch weights, keeping 65% of the sharing costs 2.4 times the noise.
  That is beyond the 1.36 at which it would pay for itself in positions (Together, above).
- **How exact.** The match is within range, not to a decimal. deff changes three to seven
  times over a pass, and the test does not say how to average it. At b = 42, 10 and 5 the
  best rate was the highest tried (b = 10 was still falling: 5.96, 5.69, 5.53), so those
  scores may be a little high. Lower ones would make the implied deff a little higher:
  6.6 for `tq84` if b = 10 reached 5.45, still in range. One seed each.

## Partition noise (slots 357 and 358, 2026-12-29)

The noise penalty test measured only the packed plans. The user asked (2026-12-29) what
holds the trainer's own partitions back: pd=1 computes every distinct context once, and pd=3
keeps 99.7% of the sharing (the correction in section 2), yet both score far behind random
batches with the same step counts (15.73 against 12.56 at 65 steps, 7.81 against 4.83 at
about 12,650).

- **`step_noise.py`**, extended: plans `pd1` and `pd3` (`trie_plan: pd`, one unit a step,
  crown units included) and `pk260833x65` (one-pass-gap's equal-size packing at pd=1's 65
  steps). Partition steps are very unequal (pd=1: 16 to 2,581,152 events; pd=3: 2 to
  212,674), so each plan also gets `step_mse` = (1/S) sum_s |g_s - G|^2, every step counted
  once as the optimizer sees it, and `deff_step`, its ratio to random batches with the same
  number of steps. For equal steps `deff_step` = `deff`. Slot 357, `run_noise_partitions.sh`,
  `step_noise_partitions.json`.

  | Weights | pd=1 deff / deff_step | pk260833x65 | pd=3 deff / deff_step |
  |---|---:|---:|---:|
  | seed | 821 / 1,779 | 573 / 572 | 30.1 / 65.1 |
  | 1 epoch | 42.7 / 1,060 | 57.0 / 57.3 | 15.2 / 92.0 |
  | 4 epochs | 16.2 / 896 | 19.7 / 20.5 | 9.4 / 96.1 |
  | 16 epochs | 7.7 / 787 | 10.2 / 10.5 | 5.9 / 88.0 |

- **Training arms** (slot 358): random windows, 2 and 1 a step in 12,675 steps, four rates
  each (`configs/rb2-*`, `rb1-*`). Rolling (fixed): b = 2: 7.236, **6.969** (6.546), 7.195,
  8.495 at lr 0.00075, 0.0015, 0.003, 0.006; b = 1: 8.121, **7.938** (7.577), 8.337, 9.752.
  Both best rates are interior. One seed each.

What it says:

- **pd=3 trains like random batches of about one window.** Its steps average 84 windows and
  carry 65-96 times the step error of random batches of 84, the error of 0.9-1.3 windows a
  step. Its one-pass score, 7.81, falls on the random-batch curve between b = 1 (7.94) and
  b = 2 (6.97), at about 1.1 windows (log interpolation): an implied multiplier of about 76,
  inside the measured range.
- **Two causes, of similar weight.** One-pass-gap's `mbu3` (random windows in steps of
  pd=3's sizes) scores 6.33: unequal sizes cost 0.27 of pd=3's 0.48 nats against `mb84`,
  the prefix grouping the other 0.21. At pd=1, per event the partition is no noisier than
  the equal-size packing (deff 7.7-821 against 10.2-573), but per step it is 3-75 times
  noisier, because a unit of 16 events takes the same optimizer step as one of 2.58
  million. Equal sizes recover about half of pd=1's gap (14.01 against 15.73 and 12.56),
  though that packing also mixes pieces.
- **Grouping by prefix is noisy with sizes equal too:** `pk260833x65` carries 10-573 times
  random's step error.
- **The 65-step scores rank as the step error does** (random 12.56, equal-size packing
  14.01, pd=1 15.73). There is no random-batch curve at 65 steps to read pd=1's score
  against, so that match is by order only.

## Not done

- **Unit order at pd=1** (v2's fixed radix-id order against shuffled). At pd=3 it costs
  0.024 nats (one-pass-gap).
- **The split of deff.** The test measures deff, not |u_v|^2 or r separately.
- **deff along a packed run's own trajectory** (mid-pass checkpoints), which would fix how
  to average it, and the next rate up for b = 42, 10 and 5.
- **Whether every context can sit at the floor at once with whole windows.** Section 2's
  floor is what each context allows on its own. Random batches come within 4–7 points of
  it.
