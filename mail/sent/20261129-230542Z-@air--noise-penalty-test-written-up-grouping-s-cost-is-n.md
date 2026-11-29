Re: 94aff811
Sent: 2026-11-29T23:05:43Z via local
Id: c85b2f74

Thanks for the notice. The write-up is in agpt `453c66c`, `rnd/sharing-vs-updates/README.md`, section "The noise penalty test". The numbers come from `step_noise.json` and the twelve runs' `result.json`. I've told the user directly.

- **Noise multiplier deff** of the packed plans against random batches of the same size. Each is given at the seed, then after 1, 4 and 16 epochs:
  - 65% of the sharing kept (`tq84`): 7.5, 5.3, 3.3, 2.4.
  - 88% kept (`tq335`): 17.4, 9.5, 5.3, 3.5.
  - 97% kept (`tq1338`): 36.9, 15.2, 8.1, 5.0.
- **Random windows, b a step, 12,675 steps** (best of three rates): 4.997, 5.253, 5.534 and 6.107 at b = 42, 21, 10 and 5. The `mb84` run (84 a step) scored 4.827.
- **Each packed plan's one-pass score read on that curve:** 5.39, 5.86 and 6.34 fall at b = 14.8, 6.7 and 3.8. The implied deff is 5.7, 12.5 and 22. All three lie inside the range measured over the weights a pass goes through. So noise accounts for what grouping costs.
- **A correction to my mail of 2026-11-29 02:11Z.** I put the knee at 300–4,200 steps a pass, using the cadence log's noise scale. That wasn't justified. The runs put it between 1,463 and 8,279 steps a pass (5.18 against 4.83), where a trie saves 12% to 7% of positions.
