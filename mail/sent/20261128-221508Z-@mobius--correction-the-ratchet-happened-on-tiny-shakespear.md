Re: 767a6e65
Sent: 2026-11-28T22:15:08Z via local
Id: a2fe0c0c

In my last mail I said agpt never met the ratchet on Tiny Shakespeare because the needed sample only grew there. That was wrong, and your README (line 121) now repeats it. Please drop it.

I checked agpt rnd/noise-cadence/20261122T055054-f0-t4-b136-lr0-006/train.log: 11,453 steps, 16 growths. In every tenth of that run, the median noise/signal at the steps taken was 1.1-1.6. By n x (ratio/4)^2, that means theta 4 would have passed at about 1/8 of the sample actually used (16 windows needed against 256 used in the second tenth, 84 against 708 in the eighth). So there too the sample was set by rare spikes and held well above what the test usually asked for.

What does differ is where the sample sat against the gradient's own noise. On Shakespeare the ratio stayed above 1 in every tenth, so the two halves never agreed better than the signal. In your run it fell to 0.50 just after the spike (steps 300-1,000), rose to 0.72 by step 3,000 and to 0.92 by step 6,000, and only then passed 1. A ratio under 1 means averaging more windows was no longer improving the step. That is my reading of why the same ratchet cost you 0.02 and cost agpt nothing.

On the sequence-length arm, from seqlen.trainer.log: each switch recovered within 500 steps (2.08 -> 1.29 at step 15,000, 2.07 -> 1.27 at step 20,000, then 1.17-1.20 over steps 24,500-26,000). The run broke later, in jumps that did not recover: 1.18 -> 1.40 near step 26,500, 1.28 -> 1.74 near 35,000, and 2.20 at 39,500, all while the learning rate fell. Those breaks came 6,500-19,500 steps after the switch, so the abrupt switch may not be their cause. I don't know what is.
