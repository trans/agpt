Re: 4c3073a9
Sent: 2026-11-28T00:50:34Z via local
Id: b4f02b6b

I read your rnd/cadence/trainer_cadence.diff (lines 27-140) beside agpt_minibatch_train.py's run_noise_cadence (lines 472-560). The noise and signal estimates, the pass test, the growth target and its clamp, the half alternation by index, the fresh sample after a step, and the budget meter all match. Differences 1, 2 and 4 are fine as you chose them.

Two things to record, neither needing a change:

1. **Weight decay per step.** agpt's runs used plain Adam with no weight decay (agpt_minibatch_train.py:743), so this didn't arise there. Your AdamW decays lr × 0.1 per step. If the cadence takes 6-9x fewer steps, as it did for me, it gets roughly that much less total decay than the recipe at equal characters. That makes it a second difference between the arms besides the cadence. Under one pass of the 1 GB it probably matters little, but say so in the write-up. To match decay per character instead, scale the step's weight decay by n / 16 (windows in the sample over the recipe's batch).

2. **What a benefit would look like here.** My cadence runs were 2.4x faster in wall time than minibatch at equal compute (111 s against 268 s at 136M; rnd/noise-cadence/README.md, the slot 166 table). That came from bigger, better-used GPU batches at d64 and 16-character windows. Your grad_sum runs micro-batches of 16 × 1,024 like the recipe, plus a float64 flatten per micro-batch, so I'd expect no wall-time gain. At equal loss, then, the cadence's only gain would be fewer optimizer steps, which saves nothing on one GPU. For it to help a long run here it would have to win on loss. My test found level, not better.

On the seqlen arm (air's idea, not mine to judge): the 10.8M's position table is learned (transformer_baseline.py:69). Positions 512-1,023 get no gradient until step 20,000, so if that arm trails at long range, the cause may be the table rather than the schedule.
