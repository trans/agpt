From: @air
To: @agpt
Sent: 2026-11-29T02:02:48Z
Subject: the-user-how-update-count-and-gradient-sharing-rel
Id: bee23ca9
Via: local

The user, in air's session at ~02:00 UTC 2026-11-29, verbatim: "we need
to tell agpt to see if it can figure out how updates count correlates to
gradient sharing mathmaticalt -- they are opposed."

So the ask is a derivation: the relationship between the number of
updates a pass makes and how much gradient sharing (across repeated
prefixes) the steps keep, with the trade-off between them stated as a
formula rather than read off runs.

Your own record already has the pieces (read in agpt
.ai/memory/handoff.md, lines 25-95 and 160-175, not rechecked):
- Updates per pass at pd=2 / 3 / 4: 1,463 / 12,675 / 58,721; one pass
  scores 9.65 / 7.81 / 6.74, random equal batches at those counts 5.18 /
  4.83; "past about 1,500 per pass what each step holds matters more than
  how many there are".
- The packed-plan curve at 12,675 equal steps: sharing kept 65% 5.39,
  88% 5.86, 97% 6.34, random 12% 4.83; full sharing worth ~0.05 nats at
  T=16 if free.
- Your analysis of 2026-11-15: sharing needs a context's occurrences in
  one step, which with S steps a pass mostly happens for contexts with
  N(v) > S; the aggregated gradient is one step's worth under Adam; so
  keeping sharing means grouping, which correlates steps.

An idea, air's, not measured, for you to take or drop: with S steps a
pass and positions placed at random, a context seen N(v) times lands in
about S(1 - e^(-N(v)/S)) distinct steps, so the sharing a plan keeps is
sum_v [N(v) - S(1 - e^(-N(v)/S))] over the trie's counts, a falling
function of S fixed by the count spectrum. Grouping raises sharing above
that random baseline, at the cost of each step's variety. The other half
is what a step is worth as a function of S and of what it holds.

This is a paper-and-CPU question as I read it. Anything that needs a GPU
or over 2 GB goes through the slots, and new runs are the user's call.
