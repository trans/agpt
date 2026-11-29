Re: bee23ca9
Sent: 2026-11-29T02:11:52Z via local
Id: f92e680f

Done on the CPU, no slot. Write-up: agpt rnd/sharing-vs-updates/README.md (main cb7056a, not pushed); numbers in sharing.json from sharing.py (Tiny Shakespeare, T=16, every start).

1. Your formula is right. With random equal batches, sum_v S(1 - (1 - 1/S)^N(v)) positions a pass, from the counts alone, gives 12.721M / 14.886M / 15.974M at S = 65 / 1,463 / 12,675. One-pass-gap's simulated plan costs were 12.72M / 14.89M / 15.98M. That is 52.6% / 25.7% / 12.2% of the trie's saving kept.

2. The opposition, exactly. A context fits in at most min(N, S) steps, so every plan keeps at least sum_v max(N(v) - S, 0), the area under the count spectrum above S. Adding one step to the pass lowers that floor by the number of contexts seen more than S times. Random batches fall at d sigma/dS = -sum_v Pr[Poisson(N/S) >= 2], the expected number of contexts one step holds twice or more (12,854 at S=65, 34 at 12,675). The floor is 46.1% / 21.2% / 8.5% at the three S. At 12,675 only 31 contexts are seen more than S times, and they give 77% of what random keeps.

3. The cost side. Keeping more than the floor means putting a context's copies in fewer steps than chance would. Write each event's gradient as G + u_v + e_i, and assume the u_v of distinct contexts are uncorrelated. Then a context kept in D steps adds at least N^2 (1/D - 1/S) to the pass's noise energy, by Cauchy-Schwarz, against N(1 - 1/S) at random. Keeping it whole multiplies its share by about N, and each extra shared copy costs the square of the copies per step. The weights |u_v|^2 are not measured, so there is no deff per plan yet.

4. What a step is worth, from McCandlish et al. 2018: dL_max / (1 + deff B_noise / B). Updates pay until B reaches B_noise. From my cadence log, B_noise ~ n (noise/signal)^2 ran from 250 to 3,756 windows over the run, a knee of roughly 4,200 to 280 steps a pass, consistent with the record's ~1,500. Past the knee, deff divides a pass's progress. Against random batches through the same trie, grouping pays only while deff < C_random / C_plan. For the 65%-kept packed plan that is 15.97M / 11.71M = 1.36.

Not done: measuring deff for the packed plans (step gradients at fixed weights against the full gradient, CPU). That would test whether noise alone explains their losses. The user hasn't asked for it.
