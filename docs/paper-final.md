# Prefix-Trie Factorization of Autoregressive Gradient Descent

**Thomas Sawyer** &nbsp; `transfire@gmail.com`

*Draft of the final version, 2026-12-16, revised 2026-12-29. It supersedes the preprint v1.0
(2026-04-19), whose empirical section was withdrawn. The rough drafting
document is `docs/paper.md`.*
*Code and experiment record: https://github.com/trans/agpt*



## Abstract

Autoregressive language models are trained on windows drawn from a corpus,
each treated as an independent example. Within a window of $T$ tokens,
however, the training objective depends on the corpus only through the
counts of its prefixes. We reformulate training over a prefix trie of the
corpus, in which each distinct context is computed once, and show that the
gradient factorizes exactly through shared prefixes: the trie gradient
equals the sum of the window gradients. We implement the reformulation for a
character-level transformer, verify it to finite-difference precision, and
measure what it buys.

In our measurements it does not make training more efficient. A context's
computation can be shared only among its occurrences that fall in the same
optimizer step. From the corpus's count spectrum we give, in closed form,
the least sharing any schedule of $S$ steps keeps and the sharing random
batches keep. The random-batch formula predicts measured costs to 0.1%, and
the sharing it gives falls as steps are added. Partitions of the trie keep
nearly all of the sharing (all of it in 65 steps a pass, 99.7% in 12,675),
but only by grouping a context's occurrences into the same step, in steps
of very unequal size. Measured directly at 12,675 steps a pass, the steps
of grouped schedules carry 2.4 to 96 times the gradient error of random
batches, and they score like random batches that many times smaller: a
partition with 12,675 steps of 84 windows on average trains like random
batches of one window. Sharing is opposed to the number of well-mixed
updates. Where minibatch training works well, random batches keep
7–12% of the positions. What remains is the trie as data. It is a
sufficient statistic of the window objective, and counts taken from a
larger text improve it by about 0.05 nats. A trained model's predictions,
for their part, depend mainly on the last five or so characters, the shape
of the same contexts' suffix tree.



## 1 Introduction

A language model is trained on windows of $T$ tokens cut from a corpus, and
each window is computed as if it were the only one. Windows overlap in what
they contain, however. Two windows that begin with the same characters
compute the same activations for those characters. On the training text of
Tiny Shakespeare with $T = 16$, 47.5% of the positions a pass computes
repeat a context that is computed elsewhere in the same pass.

The repetition can be removed. Gather the windows into a prefix trie: each
distinct context becomes one node, carrying the counts of the characters
that follow it. A causal model's computation at a position depends only on
the window's characters up to that position. The training objective can
therefore be written as a count-weighted sum over the trie's nodes, and
reverse-mode differentiation over the trie gives exactly the sum of the
window gradients (§3). This promises three things: computation in
proportion to distinct contexts rather than positions; one backward
application per shared prefix; and steps whose gradient is exact over all
the occurrences they hold.

We built an exact trainer for a small character-level transformer and
compared trie schedules with ordinary minibatch training of the same model
under a fixed evaluation protocol. The three promises hold, and in our
measurements they do not make training more efficient. A context's
occurrences can share computation only when they fall in the same
optimizer step. Random batches keep little of the sharing at the step
counts where minibatch training works well, 7–12% of the positions, and
less with every step added. Partitions of the trie keep nearly all of it at
any step count we used: a partition by the first character keeps all of it
in 65 steps a pass. They do so by grouping a context's occurrences, with
its extensions, into the same step, and the steps differ in size by
orders of magnitude. Such a step is a far noisier estimate of the gradient
than a random batch: at 12,675 steps a pass we measure 65 to 96 times the
error, and the partition's score is that of random batches of about one
window. The trade-off is between sharing and the quality of each step.

What remains is the trie as data. Within a window the objective depends on
the corpus only through the trie's counts, and those counts can be improved
from a larger text. A trained model, for its part, predicts mainly from the
last five or so characters, which is the shape of the suffix tree of the
same contexts.

**Contributions.**

1. An exact factorization of the window gradient over the prefix trie
   (§3.2), and an implementation for a transformer that is exact in
   practice, including the gradient through ancestors' keys and values
   (§3.5, §5.2).
2. Closed forms, in the corpus's count spectrum, for the least sharing a
   schedule of $S$ steps keeps and for the sharing that random batches keep
   (§4), the latter predicting measured costs to 0.1% (§5.5). Partitions
   keep nearly all of the sharing at the step counts we used, so keeping
   it as steps are added costs step quality, not computation.
3. Measurements of how much sharing exists. It is concentrated in short
   contexts, its share falls as $1/T$, and it grows only logarithmically
   with the corpus; at a fixed batch size, the share a step keeps does not
   grow with the corpus at all (§5.5).
4. A bound on how unevenly grouping spreads a context's copies over steps,
   which bounds the added step noise under a stated assumption, and a
   measurement of that noise for packed schedules and for the trainer's
   own partitions: their one-pass scores are those of random batches with
   the same measured step error (§4.4, §5.6).
5. The choice of tree for partitioned training. Units of the prefix trie
   group contexts by their least predictive character, while units of the
   suffix tree are batches sorted by target and cost 0.6–0.9 nats (§5.4).
6. The trie as data: counts from a larger text improve the objective, and a
   trained model's predictions and final states are set mainly by the last
   five or so characters (§6).



## 2 Related work

**Count-based language models.** Smoothed $n$-gram models estimate
next-token distributions from context counts (Kneser and Ney, 1995; Chen
and Goodman, 1998); KenLM is a standard implementation (Heafield, 2011).
Variable-order models keep their contexts in a suffix tree: prediction
suffix trees (Ron et al., 1996) and context-tree weighting (Willems et al.,
1995). Suffix arrays (Manber and Myers, 1993) store every context of a
corpus in linear space. Count models of unbounded order run on a corpus's
suffix tree (Wood et al., 2009; Shareghi et al., 2015) or suffix array,
which infini-gram scales to very large corpora (Liu et al., 2024). The kNN-LM
combines a neural model with retrieval from a datastore of contexts
(Khandelwal et al., 2020). Our trie is the same kind of object as these
models' context stores. We first ask whether it can organize the training
of a neural model, and then what it is worth as data for one.

**Shared prefixes in transformers.** At inference, computing a shared
prefix once is standard practice. RadixAttention keeps the key–value cache
in a radix tree so that requests share it (Zheng et al., 2024), and
Hydragen decomposes attention over a shared prefix (Juravsky et al., 2024).
In training, prefix sharing has so far been used within a single step.
Preference optimization packs a prompt's chosen and rejected responses so
that the prompt is computed once (Wang and Hegde, 2024), and GRPO training
encodes a group's shared prompt once (Liu et al., 2025). Agentic training
merges rollouts into a prefix tree that is computed once in the forward and
backward passes (Wang et al., 2025; Zhan et al., 2025; Zhang et al., 2026),
and the shared prefix's backward can run once on the summed gradients of
its continuations (Li et al., 2026). Tree Training states the identity of
§3.2 for its trees: averaging the loss over branches equals a per-token
loss weighted by the share of branches through each token (Wang et al.,
2025). In all of these the shared prefix belongs to one optimizer step by
construction. We share every context across a whole corpus, and that makes
the question of §4, how sharing interacts with the number of steps,
unavoidable. We found no earlier work that trains a neural model over a
prefix trie of its whole corpus. The closest older idea is maximum-entropy
language model training whose full-batch iterations cost time linear in
the number of distinct histories (Wu and Khudanpur, 2000).

**Batch size, gradient noise and update count.** The gradient noise scale
predicts the batch size beyond which larger batches stop paying
(McCandlish et al., 2018). Growing the batch during training can replace
learning-rate decay (Smith et al., 2018), and large batches can generalize
worse (Keskar et al., 2017). Diverse minibatches lower gradient variance
(Zhang et al., 2017), and large batches pay only when per-example gradients
differ (Yin et al., 2018); grouping a context's occurrences into one step is
the opposite choice. Our grouped schedules differ from random
batches of the same size in which examples a step holds, not only in how
many; the noise multiplier of §4.4 measures that difference.

**Exact and variance-reduced gradients.** Stochastic average gradient
methods reuse stored per-example gradients to reduce variance (Schmidt et
al., 2017). Quasi-Newton methods such as L-BFGS (Liu and Nocedal, 1989)
need gradients accurate enough for their curvature estimates.

**Soft and multi-token targets.** Training on full distributions rather
than one-hot targets is the basis of distillation (Hinton et al., 2015).
Sathe and Sarawagi (2024) train on next-token distributions aggregated from
$n$-gram counts, the nearest published counterpart of the soft targets of
§6.2. Multi-token prediction
trains on targets beyond the next token (Qi et al., 2020; Gloeckle et al.,
2024; DeepSeek-AI, 2024).



## 3 Training over the prefix trie

### 3.1 The window objective as a trie objective

Let the training text be $c_1 c_2 \cdots c_n$ over an alphabet $\Sigma$. The
window that starts at $i$ is $c_i \cdots c_{i+T}$, and it gives $T$
predictions: $c_{i+t}$ from $c_i \cdots c_{i+t-1}$ for $t = 1, \dots, T$.
With one window for each of the $W$ start positions, the objective is

$$
L(\theta) = -\sum_{i=1}^{W} \sum_{t=1}^{T}
\log \pi_\theta\left(c_{i+t} \mid c_i \cdots c_{i+t-1}\right).
$$

A *context* is a string $v$ with $1 \le |v| \le T$ that begins at least one
window. Let $N(v)$ be the number of windows that begin with $v$, and
$n(v, x)$ the number that begin with $v x$, so that
$\sum_x n(v, x) = N(v)$. Grouping the terms of $L$ by context gives

$$
L(\theta) = -\sum_{v} \sum_{x \in \Sigma} n(v, x) \log \pi_\theta(x \mid v).
$$

The contexts form a prefix trie $\mathcal{T}$ of depth $T$, in which the
parent of $v$ is $v$ without its last character. There are $P = WT$
predictions, $\sum_v N(v) = P$, and $V$ distinct contexts. On the training
split of Tiny Shakespeare (Karpathy, 2015) at $T = 16$, $W = 1{,}059{,}617$,
$P = 16{,}953{,}872$ and $V = 8{,}902{,}737$.

The rewriting needs one property of the model: its prediction at a position
depends only on the window's characters up to that position, with positions
counted from the window's start. A causal transformer has this property,
and so does a recurrent model started from a fixed state at each window.

The counts are what make the trie objective equal to the text's.[^counts]

[^counts]: An early version of our trainer weighted every distinct context
    equally instead. Deep contexts outnumber shallow ones in the trie by
    about $10^4$ to 1, so they dominated the gradient, and the model's
    predictions from one-character contexts reached a perplexity of about
    45, against about 12 for the corpus's bigram table (an older evaluation
    than §5.1's).

### 3.2 The gradient factorizes

In a causal transformer, the activations at position $t$ of a window (the
residual stream, and each layer's keys and values) are functions of
$\theta$ and of the window's first $t$ characters. Two windows that share
their first $t$ characters compute identical activations at positions
$1, \dots, t$. The trie computes them once: node $v$'s activations $a_v$
come from $\theta$, $v$'s last character, and the keys and values of $v$'s
ancestors.

**Proposition 1.** Let $\mathcal{G}$ be the computation graph with one copy
of $a_v$ for each node $v$, the loss term
$-\sum_x n(v, x) \log \pi_\theta(x \mid v)$ at each node, and the attention
edges from each node to its ancestors' keys and values. Reverse-mode
differentiation of $\mathcal{G}$ gives $\nabla_\theta L$, the sum of the
$W$ window gradients.

*Proof sketch.* The computation graph of a window is a copy of a
root-to-node path of $\mathcal{G}$. Merging the copies of a node across
windows is exact in the forward pass, because the copies compute identical
values. In the backward pass, adjoints propagate linearly, so the adjoint
of a merged node is the sum of its copies' adjoints. A parameter's gradient
is a sum over nodes of terms that are linear in the node's adjoint and
otherwise depend only on forward values, which the copies share. The merged
graph's gradient is therefore the sum of the copies' gradients (Griewank
and Walther, 2008). At a node with backward map $J_v^\top$ and adjoints
$g_s$ arriving from the windows $s$ that pass through it, the step is the
identity

$$
J_v^\top \Big( \sum_s g_s \Big) = \sum_s J_v^\top g_s . \qquad \blacksquare
$$

The left side is what the trie computes, and the right side is what
window-by-window training computes. For a recurrent model, a node's adjoint
arrives from its children through the recurrent state. For a transformer,
it arrives through the keys and values that all of its descendants attend
to. This second path is easy to miss: our first implementation sent it to
$W_k$ and $W_v$ but not back through the ancestor's own computation
(§5.2).

### 3.3 What the factorization promises

1. **Less computation.** The forward and backward passes process $V$ nodes
   instead of $P$ positions: $P - V = 8{,}051{,}135$ fewer, 47.5%, for Tiny
   Shakespeare at $T = 16$.
2. **One backward application per shared prefix.** Adjoints are summed
   before they pass through a node, not after.
3. **An exact gradient.** A pass over the whole trie computes the full
   gradient, free of sampling noise, and a step over part of the trie is
   exact over all the occurrences of the contexts it holds.

All three hold. The rest of the paper explains why, in our measurements,
they did not make training more efficient.

### 3.4 Schedules

<!-- Figure 1: windows, the prefix trie with counts, and a partitioned pass against random batches. Drawn in TikZ for the LaTeX version. -->

*[Figure 1, a diagram of windows, the prefix trie with its counts, and a
partitioned pass beside random batches, is drawn for the LaTeX version.]*

Let $S$ be the number of optimizer steps a pass takes.

- **The full trie** ($S = 1$) takes one step on the full gradient. It is
  full-batch gradient descent, and it keeps all of the sharing.
- **Partitioned training** at depth $k$ ("pd $= k$") takes one step for
  each subtree rooted at a depth-$k$ context, carrying that context's
  ancestors as context, and one step for each node that ends shallower than
  depth $k$, so that every context's predictions are trained once a pass. At
  $T = 16$ on Tiny Shakespeare this gives 65 steps a pass at pd $= 1$,
  1,463 at pd $= 2$ (1,401 subtrees and 62 shallower nodes), 12,675 at
  pd $= 3$ (11,481 and 1,194) and 58,721 at pd $= 4$ (49,983 and 8,738).
  At pd $= 1$ the units are the root children's subtrees, which share no
  contexts, so a pass computes each distinct context once and keeps all of
  the sharing. The units vary widely in size.
- **Random batches** cut the $W$ windows into $S$ steps of $B = W/S$. A
  trie built over each batch shares the computation within it.
- **Adaptive batches** sample windows through the trie and size each batch
  by its measured gradient noise (§5.9).

**Which tree.** The prefix trie roots each context at its oldest character.
The suffix tree of the same contexts roots each at its newest character.
Both hold the same contexts with the same counts, so the objective and the
full gradient are the same, and at $S = 1$ the choice is bookkeeping. The
two trees differ when a pass is partitioned. A pd $= 1$ unit of the prefix
trie holds every context that begins with one character. A pd $= 1$ unit of
the suffix tree holds every context that ends with one, so all of its
targets follow the same character (§5.4).

### 3.5 Implementation

The trainer is written in CUDA for a pre-LayerNorm transformer with rotary
position embeddings (Su et al., 2024) and an untied output head. It stores
the trie in radix form, with unary chains collapsed into edges. Attention
at a node reads only its ancestors, so subtrees under different root
children share no positions. The key–value cache is therefore allocated per
subtree, and a step runs forward and backward over one subtree. Appendix A
gives the memory engineering.

Two parts were needed for exactness. The first is the gradient through
ancestors' keys and values: a second pass over internal nodes, deepest
first, carries each node's accumulated key and value adjoints back through
its own computation, at 18% extra time. The second is a set of
synchronization barriers in shared reductions (§5.2).



## 4 Sharing against update count

This section derives, from the counts alone, how much sharing a schedule
can keep and what keeping more costs.

### 4.1 Accounting

A trie trainer computes each context once in every step that holds it. If a
schedule's $S$ steps hold context $v$ in $D(v)$ of them, a pass computes
$C = \sum_v D(v)$ positions and keeps

$$
\sigma = P - C = \sum_v \big( N(v) - D(v) \big)
$$

of the sharing. The full trie keeps $\sigma = P - V$, the most possible, and
so does partitioned training at pd $= 1$. Let $F(n)$ be the number of
contexts with $N(v) \ge n$, the corpus's count spectrum.

### 4.2 The floor, and partitions

A context cannot be computed in more steps than it has occurrences, or
than there are steps: $D(v) \le \min(N(v), S)$. So every schedule with $S$
steps keeps at least

$$
\sigma_\text{floor}(S) = \sum_v \max\big( N(v) - S, 0 \big)
= \sum_{n > S} F(n).
$$

Each added step lowers the floor by $F(S + 1)$, the number of contexts seen
more than $S$ times.

The floor bounds what a schedule must keep, not what it can keep.
Partitions sit at the other end. A partition's units carry their ancestors
as context, so a context shallower than depth $k$ is computed once for
each unit leafward of it, and every context of depth $k$ or more exactly
once. At pd $= 1$ nothing is
repeated. At pd $= 3$ a pass computes 23,822 positions more than the full
trie, by the trainer's own count, and keeps 99.7% of the sharing in 12,675
steps. Sharing and update count are therefore not opposed by counting
alone. Between the floor and the full saving, where a schedule lands
depends on how it groups contexts into steps. Random batches land just
above the floor (§4.3, §5.5). What a partition pays for its sharing is in
what its steps hold (§4.4).

### 4.3 Random batches

If the windows are cut at random into $S$ equal steps, each of $v$'s
occurrences lands in a given step with probability $1/S$. Treating the
occurrences as placed independently gives

$$
\mathbb{E}\, D(v) = S \left( 1 - (1 - 1/S)^{N(v)} \right),
\qquad
\sigma_\text{rand}(S) = \sum_v \Big[ N(v) - S \left( 1 - (1 - 1/S)^{N(v)} \right) \Big].
$$

Equal batches of $B = W/S$ windows draw without replacement, and for them
the exact expectation is
$\mathbb{E}\, D(v) = S \big[ 1 - \binom{W - N(v)}{B} \big/ \binom{W}{B} \big]$.
On Tiny Shakespeare at $T = 16$ the two differ by at most 3,000 positions
(0.02%) up to 12,675 steps a pass, and by 0.07% at 65,000, so we use the
simpler form.

Each added step gives up about
$\sum_v \Pr[\text{Poisson}(N(v)/S) \ge 2]$ positions: the expected number of
contexts that one step holds twice or more. A random batch is an unbiased
sample of the windows, and for steps of that kind sharing and update count
are opposed: $\sigma_\text{rand}$ falls with every added step.

**Corpus size.** Write $N(v) = p_v W$ and fix the batch size, so that
$S = W/B$. Then the share of positions that random batches save is

$$
\frac{\sigma_\text{rand}}{P} \approx \frac{1}{BT} \sum_v
\left[ p_v B - 1 + e^{-p_v B} \right],
$$

which does not contain $W$. A context shares within a step only if a batch
is likely to hold two copies of it, $p_v B \gtrsim 1$. A larger corpus
raises the ceiling, the full trie's saving, but at a fixed batch size what
a step keeps depends on how often a context recurs within one batch, not
within the corpus.

### 4.4 Grouping costs step noise

To keep more than random batches do at the same $S$, a schedule must put a
context's occurrences into fewer steps: it must group them. Partitions are
the extreme case. Write each prediction's gradient at the current weights
as

$$
g_i = G + u_v + e_i ,
$$

where $G$ is the full gradient, $u_v$ the mean of $g - G$ over the
occurrences of $i$'s context $v$ (the part they share), and $e_i$ the rest.
Let step $s$ hold $E_s$ predictions, $k_s(v)$ of them in context $v$. The
step's gradient $g_s$ is the mean over its predictions, and since
$\sum_v N(v) u_v = 0$ its error from the shared parts is
$\frac{1}{E_s} \sum_v \big( k_s(v) - E_s N(v)/P \big) u_v$. For equal steps
of $B$ windows, $E_s = BT$ and the coefficient is $k_s(v) - N(v)/S$.

How unevenly a schedule spreads $v$'s copies is measured by
$Q(v) = \sum_s \big( k_s(v) - N(v)/S \big)^2$. Two facts about $Q$ need no
assumption. Random placement, treated as independent, gives
$\mathbb{E}\, Q(v) = N(v)(1 - 1/S)$; equal batches drawn without
replacement multiply this by $(W - N(v))/(W - 1)$. And a schedule that holds
$v$ in $D(v)$ steps has, by the Cauchy–Schwarz inequality,

$$
Q(v) \ge N(v)^2 \left( \frac{1}{D(v)} - \frac{1}{S} \right).
$$

The bound is convex in the sharing kept at $v$: the marginal cost of
another shared copy is $(N(v)/D(v))^2$, the square of the copies per
occupied step. Keeping a context that occurs $N(v) \le S$ times in a single
step gives $N(v)$ times random placement's $Q$. Spreading a frequent context
evenly over all $S$ steps gives $Q = 0$, so meeting the floor needs no more
unevenness than random placement has.

$Q$ becomes step noise only under an assumption about the shared parts.

**Assumption A.** The $u_v$ of distinct contexts are uncorrelated.

Under A, and for equal steps, the steps' summed squared error from the
shared parts is $\frac{1}{(BT)^2} \sum_v |u_v|^2 Q(v)$, and the bound on
$Q(v)$ becomes a bound on the noise that grouping adds. A favours grouping
by prefix: a unit holds a context together with its extensions, whose
shared parts we expect to be positively correlated, and positive
correlation would make the true cost higher than the bound. We have not
measured these correlations, so we use the bound as a guide and measure the
noise directly (§5.6).

We summarize a schedule by its **noise multiplier** $d_\text{eff}$: its
per-prediction noise energy $\frac{1}{S} \sum_s E_s |g_s - G|^2$, divided by
that of random batches. For random placement this energy is about
$\operatorname{tr} \Sigma$, the trace of the per-prediction gradient
covariance, whatever the step size, so the ratio compares schedules whose
steps differ in size. A step with $d_\text{eff}$ times random batches'
noise has the second moments of a random step with $1/d_\text{eff}$ as many
predictions: for steps of $B$ windows, a random batch of $B/d_\text{eff}$.

### 4.5 When grouping pays

A rough criterion follows if two simplifications are granted: that a step's
value depends on its noise alone, so that a grouped step with multiplier
$d_\text{eff}$ is worth a random step of $B/d_\text{eff}$ windows, and that
$d_\text{eff}$ is constant over a pass. A grouped schedule that computes
$C_\text{plan}$ positions then makes steps worth random batches of
$B / d_\text{eff}$ windows, which would compute about
$C_\text{rand} / d_\text{eff}$ positions. Grouping pays only while

$$
d_\text{eff} < \frac{C_\text{rand}}{C_\text{plan}} .
$$

Neither simplification holds exactly. The multiplier falls three- to
sevenfold over a pass (§5.6), so we use the criterion as a heuristic.



## 5 Experiments

### 5.1 Setup

- **Model.** A character-level transformer (Vaswani et al., 2017) with
  $d_\text{model} = 64$, 2
  layers, 4 heads, $d_\text{ff} = 256$, rotary position embeddings,
  pre-LayerNorm (Xiong et al., 2020) and an untied output head: 108,481
  parameters.
- **Data.** Tiny Shakespeare (1,115,394 characters) with a fixed held-out
  split of 10 chunks of 5,576 characters sampled across the text (5%), the
  rest for training. Windows have $T = 16$ unless stated, one for every
  start position. Some experiments use PG-19 (Rae et al., 2020).
- **Metric.** Byte perplexity from lm-evaluation-harness's rolling
  log-likelihood (Gao et al., 2024; version 0.4.12) on the held-out chunks,
  scored chunk by chunk. Rolling windows are disjoint blocks of $T$ characters, so a
  prediction has between 1 and $T$ characters of context. Scores are
  therefore higher than with a fixed full window: checkpoints that score
  3.82 with a fixed 32-character window score 4.89–4.95 here. Differences
  are given in nats, the difference of log perplexities.
- **Trainers.** The trie trainer of §3.5, and a minibatch trainer of the
  same model in PyTorch. Both use Adam (Kingma and Ba, 2015) unless stated.
- **Seeds.** Most comparisons use one seed. Where more were run, we give
  their spread.

### 5.2 The implementation is exact

With a float32 key–value cache and TF32 matrix products off, the trie
trainer's per-unit gradients match a float64 PyTorch transformer as closely
as float32 PyTorch does. Finite-difference checks give a ratio of 1.0000.
A replay in PyTorch reproduces the trainer's runs within 0.4%, and it uses
no trie: it trains on ordinary text windows, each step taking the
predictions that one trie unit holds, selected by a loss mask, in the
trainer's order. After one pass it scores 15.716 against the trainer's
15.734 at pd = 1, and 7.795 against 7.813 at pd = 3. Training on the trie
is training on the text, grouped and ordered by the trie.

Two defects had to be found first. Without the ancestor pass of §3.5, the
gradient through ancestors' keys and values reached only $W_k$ and $W_v$,
and the gradient was 35° off at one checkpoint. Missing barriers in shared
CUDA reductions corrupted about 0.3% of per-query losses, by up to 20
times. A bfloat16 cache and TF32 products put 1–4% errors into unit
gradients, and up to 67% in some small units. At this size they buy no
measurable speed, so we use full precision throughout. The comparisons
below are therefore between schedules, not implementations.

### 5.3 Trie training against minibatch training

![Figure 2](figures/one_pass_vs_steps.png)

*Figure 2. Byte perplexity after one pass against optimizer steps per pass, for trie units (pd = 1–4) and for random batches with the same number of steps. Random batches improve up to the knee, between 1,463 and 8,279 steps a pass (shaded, §5.7). Numbers in Table C1.*

- **More updates help trie training,** and random batches with the same
  number of updates do much better still.
- **All of the sharing, and the worst score.** pd = 1 computes each
  distinct context once a pass, 8.90M positions in 65 steps, and scores
  15.73 after one pass. Random batches with the same 65 steps compute
  12.72M positions and score 12.56. Packing the trie into 65 steps of equal
  size, still keeping all of the sharing, gives 14.01, half of pd = 1's
  gap of 0.225 nats. Equal sizes also put several pieces of the trie into
  each step, so this does not separate the units' sizes from what they
  hold.
- **Two sources of pd = 3's gap of 0.48 nats.** About 0.27 comes from the
  units' unequal sizes: random windows in batches of pd = 3's sizes score
  6.33. The rest comes from grouping each step by a shared prefix.
- **The order of the units is not the cause.** At pd = 1, two runs with
  the units shuffled each pass land 0.040 nats below and 0.054 above the
  trainer's fixed order after one pass, inside the spread between the two
  shuffles, against 0.225 nats to random batches. Over 8 passes shuffling
  gains 0.02 to 0.06 nats. At pd = 3 it gains 0.024 after one pass.
- **Over many passes the gap narrows but does not close.** The trie
  trainer's best is 4.764, after 625 passes at pd = 1. Minibatch training
  passes that within two passes (4.66).
- **Stored gradients do not recover the variety.** Stochastic average
  gradient on pd = 1's units scores 24.94 after one pass and 14.49 after
  eight, against 15.73 and 8.71 without it. The stored gradients are a pass
  old, and under Adam they point uphill on half the steps.

### 5.4 Which tree to partition

We long expected partitioned training to suffer from the order of its data.
If each step held contexts grouped by what predicts their targets, it
would act like an unshuffled minibatch sorted by target. The trie trainer
never showed this clearly, because of the tree's orientation.

**Target skew** is the occurrence-weighted mean KL divergence of a step's
targets from the corpus's. It is 0.861 nats for suffix-tree units at any
depth, which is the mutual information of adjacent characters. It is 0.090
for prefix-trie units at $T = 8$ and 0.033 at $T = 16$, and 0.0001–0.0002
for random windows in batches of the same sizes. The oldest character of a
context says the least about its target.

**A control without the tree** trains the same model on the same contexts
and changes only how they are grouped into steps: 65 groups a pass, in a
new order each pass. Figure 3 gives canonical differences in nats, each arm
at its best learning rate.

![Figure 3](figures/grouping_cost.png)

*Figure 3. The cost of grouping, in nats, for the d64/L2 attention model at T = 16, each arm at its best learning rate. Suffix-tree groups trail prefix-trie groups by 0.6–0.9 nats. Prefix-trie groups trail random windows in batches of the same sizes early in training, and are level from pass 16. Numbers in Table C2.*

The random windows come in batches of the prefix-trie units' sizes. A
second order seed moves each arm by up to 0.09 nats (prefix-trie groups),
0.06 (random windows) and 0.18 (suffix-tree groups). With a GRU at
$T = 8$, the grouping accounts for about two thirds of the suffix tree's
pd = 1 penalty, and the GRU's reading direction for the rest.

- **The prefix trie's own cost comes early.** Prefix-trie groups trail
  random windows by 0.09–0.28 nats in the first four passes and are level
  from pass 16. One-pass training sits where this cost is largest: the
  trie trainer at pd = 1 trails random windows in batches of its unit sizes
  by 0.150 nats after one pass. The order in which units are visited
  matters less; a fixed order costs pd = 3 0.024 nats after one pass.
- **Aggregation appears to soften the sort.** Three observations point this
  way, though none is a designed test. Deeper tries mix their prefix units
  better (skew 0.090 at $T = 8$, 0.033 at $T = 16$): a prefix unit's targets
  lie 1 to $T$ characters after its root, and the farther ones depend on it
  less, whereas a suffix unit's targets all sit right after its root.
  Finer partitions cost more: grouping costs 0.150 nats after one pass at
  pd = 1 and 0.21 at pd = 3. And the cost fades with training.
- **Two roles.** A trained model's predictions depend mainly on the newest
  characters of a context (§6.3), the suffix tree's side. The prefix trie
  is the right tree to train on for the opposite reason:
  grouping by the characters that matter least keeps each step's targets
  mixed.

### 5.5 How much sharing there is

**The formulas against measurement.** On the training split at $T = 16$,
§4.3's random-batch formula predicts, from the counts alone, the positions
computed by schedules built and counted directly: 12.721M against 12.72M at
65 steps a pass, 14.886M against 14.89M at 1,463, and 15.974M against
15.98M at 12,675.

![Figure 4](figures/sharing_vs_steps.png)

*Figure 4. Sharing kept, as a share of the full trie's saving, against optimizer steps per pass (Tiny Shakespeare, T = 16). Every schedule keeps at least the floor (§4.2). Random batches sit 4–7 points above it (§4.3), and the cost counted on built schedules (circles) matches the formula to 0.1%. Partitions keep nearly all of the sharing, counted from the trainer's own logs (diamonds: all of it at pd = 1, 99.7% at pd = 3). Packed schedules at 12,675 steps a pass keep 65–97% (squares). Both group a context's occurrences, and grouping costs step quality (§5.3, §5.6). Shaded: the knee of Figure 2. Numbers in Table C3.*

Random batches sit 4–7 points above the floor, from chance clumps of rarer
contexts. Most of what they keep comes from the few contexts seen more than
$S$ times: 91% of it at 65 steps and 77% at 12,675.

The saving lies at shallow depths. Depths 1–4 hold 13% of it each, depth 8
holds 6%, depth 12 1.4% and depth 16 0.4%. The number of positions saved
stops growing past about 16 characters, so its share falls as $1/T$.

![Figure 5](figures/sharing_by_T_corpus.png)

*Figure 5. Positions saved (a) by window length on Tiny Shakespeare, where both the full trie's saving and random batches' fall as 1/T, and (b) by corpus size on the first 1M–30M characters of a PG-19 split, where the full trie's saving grows with the logarithm of the corpus but a batch of fixed size saves the same share at every size. Numbers in Tables C4 and C5.*

The full trie's saving grows with the logarithm of the corpus, by about 5.5
points at $T = 16$ for each tripling. Deep contexts rarely recur at any of
these sizes, so even a very large corpus gives out between $T = 24$ and
$T = 32$. A batch of fixed size keeps the same share at every corpus size,
as §4.3 predicts.

### 5.6 Grouping costs step noise

We built schedules that keep more than random batches do at 12,675 steps a
pass, by packing each context's occurrences into fewer steps: they keep
65%, 88% and 97% of the full trie's saving, against random batches' 12.2%.
For each we measured $d_\text{eff}$ at fixed weights: the initial weights,
and the final weights of minibatch runs of 1, 4 and 16 epochs.

**Table 1.** Noise multiplier $d_\text{eff}$ of the packed schedules.

| Weights (held-out PPL) | 65% kept | 88% kept | 97% kept |
|---|---:|---:|---:|
| initial | 7.50 | 17.4 | 36.9 |
| after 1 epoch (6.94) | 5.27 | 9.50 | 15.2 |
| after 4 epochs (5.48) | 3.31 | 5.30 | 8.06 |
| after 16 epochs (4.85) | 2.36 | 3.51 | 5.02 |

By §4.4, a schedule should then train like random batches of
$84 / d_\text{eff}$ windows with the same number of steps. Random windows
at 12,675 steps a pass, best of three learning rates, score 4.827 with 84
windows a step, 4.997 with 42, 5.253 with 21, 5.534 with 10 and 6.107 with
5. Read off this curve, the packed schedules' one-pass scores (5.387, 5.864
and 6.341) are those of random batches of 14.8, 6.7 and 3.8 windows a step:
implied multipliers of 5.7, 12.5 and 22 (Figure 6).

![Figure 6](figures/equivalent_batch.png)

*Figure 6. Grouped schedules as random batches. The curve is one pass of random windows at 12,675 steps a pass, against windows per step. Each grouped schedule's mark sits where its one-pass score falls on the curve, at an equivalent batch of 84 windows divided by its implied multiplier; its bar spans 84 divided by the step error measured at the weights its pass goes through (Tables 1 and 2). Squares: packed schedules. Diamond: the partition at pd = 3. Each mark lies inside its bar. Numbers in Table C6.*

- **The scores are consistent with the measured noise.** Each implied
  multiplier lies inside the range measured over the weights its pass goes
  through, and the three schedules rank the same way at every weight point.
  These runs do not isolate other effects of grouping, so they show
  consistency, not that noise is the whole cost.
- **Grouping costs most early.** The multiplier falls as training proceeds.
  Even at the 16-epoch weights, keeping 65% of the saving costs 2.4 times
  the noise.
- **How exact the match is.** It holds within the measured range, not to a
  decimal. The multiplier changes three- to sevenfold over a pass, and the
  test does not say how to average it. Three of the small-batch arms had
  their best score at the highest learning rate tried. One seed each.

**The trainer's partitions.** The same measurement on the partitions of
§3.4 needs one change. Their steps are unequal (2 to 212,674 predictions at
pd = 3, 16 to 2.58 million at pd = 1), and the optimizer takes one step for
each, whatever its size. Beside $d_\text{eff}$ we therefore report the
**step error**, $\frac{1}{S} \sum_s |g_s - G|^2$ with every step counted
once, as a multiple of that of random batches with the same number of
steps. For equal steps the two agree.

**Table 2.** Step error of partitions, as a multiple of random batches with
the same number of steps ($d_\text{eff}$ in parentheses).

| Weights | pd = 1 (65 steps) | equal-size packing (65 steps) | pd = 3 (12,675 steps) |
|---|---:|---:|---:|
| initial | 1,779 (821) | 572 (573) | 65.1 (30.1) |
| after 1 epoch | 1,060 (42.7) | 57.3 (57.0) | 92.0 (15.2) |
| after 4 epochs | 896 (16.2) | 20.5 (19.7) | 96.1 (9.4) |
| after 16 epochs | 787 (7.7) | 10.5 (10.2) | 88.0 (5.9) |

- **pd = 3 trains like random batches of one window.** Its steps average 84
  windows and carry 65 to 96 times the step error of random batches of 84,
  the error of 0.9 to 1.3 windows a step. Random windows at 12,675 steps a
  pass score 6.969 with 2 windows a step and 7.938 with 1 (best of four
  learning rates). pd = 3's one-pass score, 7.81, falls on that curve at
  about 1.1 windows: an implied multiplier of about 76, inside the measured
  range.
- **Two sources, of similar weight.** Per prediction, pd = 1 is no noisier
  than the equal-size packing, but per step it is 3 to 75 times noisier: a
  unit of 16 predictions takes the same optimizer step as one of 2.58
  million. Grouping by prefix is noisy with sizes equal as well (10 to 572
  times). This agrees with the scores of §5.3, where the units' sizes
  account for about half of each partition's gap.
- **At 65 steps the scores rank as the step error does** (random batches
  12.56, the equal-size packing 14.01, pd = 1 15.73). We have no
  random-batch curve at 65 steps to read pd = 1's score against.

This is where the third promise of §3.3 stops. The full trie's gradient is
exact, but a subtrie's step is a noisier estimate of the full gradient than
a random batch of the same size.

### 5.7 Where updates stop paying

One pass of random batches keeps improving as the steps a pass rise: 12.56
at 65, 5.18 at 1,463, and 4.83 at both 8,279 (128 windows a step) and
12,615 (84). The knee lies between 1,463 and 8,279 steps a pass. There,
random batches keep 26% to 15% of the full trie's saving, which is 12% to
7% of the positions.

By the heuristic of §4.5, grouping can improve on this only while
$d_\text{eff} < C_\text{rand} / C_\text{plan}$. At 12,675 steps, keeping 65%
of the saving computes 11.71M positions against random batches' 15.97M, so
it pays only if $d_\text{eff} < 1.36$. The smallest multiplier we measured
is 2.4.

We read the knee off the runs, not off a noise scale. The gradient noise
scale $\operatorname{tr}\Sigma / |G|^2$ at fixed weights is 13 windows
initially, then 5,633, 29,834 and 123,813 after 1, 4 and 16 epochs. Those
weights end a cosine schedule, where $|G|$ is smallest, so they overstate
the scale during training. The ratio also equals McCandlish et al.'s
critical batch only when the Hessian is a multiple of the identity.

### 5.8 Optimizers that use the exact gradient

The full trie's gradient is exact, which makes quasi-Newton methods usable.

- **Against plain gradient descent.** On a fixed objective of 65,536 windows
  with an exact gradient, L-BFGS reaches gradient descent's 10,000-pass
  held-out loss in 240 passes, 42 times fewer, and is still descending at
  600.
- **On the trie trainer's gradient.** Once the ancestor gradient is
  complete, L-BFGS accepts 98% of its steps, against 56% before, and
  reaches in 200 passes what took 600.
- **At equal compute, Adam on pd = 1 units stays ahead** at every matched
  point: 4.764 after 625 passes, against L-BFGS's 5.019 after 600.

Exactness pays for curvature methods, but not enough to make one step a
pass competitive.

### 5.9 Adaptive batches

- **Noise cadence.** A trainer that samples windows through the trie and
  sizes each batch by its measured gradient noise is level with minibatch
  training at equal compute: 4.567 against 4.552 at 136M positions (three
  seeds each) and 4.535 against 4.522 at 271M (two seeds each), with 5.8 to
  8.7 times fewer optimizer steps.
- **The gain is the adaptive batch, not the trie.** The same cadence on
  plain windows, without a trie, is level too (4.578 and 4.536). The trie
  saves 15–18% of the positions, worth at most 0.01 here. Growing the batch
  during training is a known lever (Smith et al., 2018).
- **Trie growth.** Growing the trie as training proceeds beats the static
  full trie at equal compute through cheap early steps (5.51 at 54M
  positions against 5.77 at 71M), and it stays behind minibatch training
  (4.66 after two passes).



## 6 The trie as data

### 6.1 Sufficiency

By §3.1, the window objective depends on the corpus only through the
counts $n(v, x)$. Two corpora with the same trie give the same loss and the
same gradient at every $\theta$, so within a window of $T$ characters the
trie is a sufficient statistic for training. A model can add nothing from
the corpus beyond the counts. What it adds is its rule for contexts whose
counts are thin, which is an assumption rather than information.

### 6.2 Soft targets and refined counts

- **Soft targets.** Minibatch training with the trie's next-character
  distribution as each position's target gains about 0.025 nats at 1–8
  epochs and $T = 16$ (6.94 to 6.77 after one epoch, 5.12 to 5.00 after
  eight). The gain halves at windows of 32–64 characters and is gone at
  128, since contexts stop repeating at about 12 characters.
- **Refined counts.** Take a 1M-character PG-19 slice's depth-8 trie, and
  count each context's continuations over the 20M- or 100M-character text
  that contains the slice. This beats the slice's own counts by 0.051–0.057
  nats under trie training (two order seeds), and by 0.058 as soft targets
  in minibatch training. It also beats training on the 4.75M-character
  text's own trie. At equal steps, minibatch training on the slice with the
  100M counts beats minibatch training on the 100M text itself (6.150
  against 6.329).
- **At depth 16** the gain grows with the count text: 0.053, 0.064 and 0.072
  nats with 100M, 1G and 10G characters. Minibatch training on the 100M
  text itself, however, now leads the slice with 10G counts by 0.014 nats.
  At this depth the slice lacks contexts, not only targets.

### 6.3 What a trained model reads

We probed the minibatch-trained d64/L2 model after 16 epochs.

![Figure 7](figures/model_reads_suffix.png)

*Figure 7. What the trained model reads. (a) Mean KL between the model's prediction and its prediction with the character j back replaced by a unigram draw (4,000 windows), at the initial weights and after 1, 4 and 16 epochs. (b) Cosine distance between the final states of windows that share their last k characters, or their first k, after 16 epochs, with random pairs for reference.*

- **Reach.** Replacing the character 4 back changes the prediction by 0.083
  nats (mean KL), 5 back by 0.017, and 6 or more back by at most 0.004.
- **Suffix, not prefix.** Windows that share their last 5 characters have
  nearly identical final states (cosine distance 0.005, against 0.845 for
  random pairs). Windows that share their first 12 characters stay nearly
  as far apart as random pairs (0.796).
- **Depth by layer.** Read through the output head (the logit lens;
  nostalgebraist, 2020), the residual stream is closest to the count
  predictions of its last 1–2 characters after the first layer, its last 3
  after the second layer's attention, and its last 4 at the output (KL
  0.107 nats, with Miller's (1955) small-sample correction).
- **The embedding** is an input code, not the bigram table. Decoded alone,
  it is worse than the unigram.

These are observations about what the model's predictions and final states
depend on. They fit a model that has learned the suffix tree of its
contexts to about five characters. They do not show that the model holds
such a tree as a data structure, since ordinary short-range dependence
would look the same in these probes. The prefix trie is the shape of the
computation; the suffix tree describes what the trained model's
predictions depend on.

### 6.4 Against Kneser–Ney

The model of §6.3 is close to a smoothed six-gram model of its training
text, and a worse one than Kneser–Ney built from the same counts. Modified
Kneser–Ney (KenLM), built on the training split and scored on every byte of
the held-out chunks through the same rolling windows, scores 4.37 when each
character is scored by the order that matches the context it has (up to
7), against the model's 4.85. With 16 characters of context for every
target, Kneser–Ney of order 7 scores 3.87 against the model's 4.32. Either
way it leads by 0.10–0.11 nats, and it leads at every context length.

The protocol matters here. A single Kneser–Ney model scores 4.97 on the
rolling windows, behind the model: near a window's start a character has
only a few characters of context, which sends Kneser–Ney to its lower
orders, and those hold continuation counts meant for backing off.

No two-layer model we trained reaches 4.37 under this protocol, and no
trie-trained model does (the lowest is 4.50, at d128 with 6 layers). Deeper
models trained by minibatches do: with 16 layers at $d_\text{model} = 64$
they score 4.23 and 4.30 (two seeds), and with 4 layers at
$d_\text{model} = 128$ 4.36 and 4.34. The gap to Kneser–Ney belongs to the
small model, not to the architecture.



## 7 Limitations

1. **Scale.** The trie measurements use a 1.1M-character corpus and a
   108k-parameter model; the count experiments go to 10G characters of
   PG-19. The counting results (§4, §5.5) hold at any scale. The knee and
   the noise multipliers depend on the model and the data and were not
   measured at larger scale. Larger models train with larger batches, where
   random batches keep more of the sharing (18.6% of positions at 4,096
   windows and $T = 16$), but at the context lengths such models use, the
   share falls as $1/T$.
2. **Seeds.** Most comparisons use one seed. Where seeds were run, their
   spread is reported, and in places it is as large as the effect.
3. **The noise reading.** The bound of §4.4 becomes a bound on step noise
   only under Assumption A, which we did not test. The equivalent-batch
   reading (§5.6) matches within the measured range of a multiplier that
   changes over a pass, with one seed per arm. The same holds for the
   partition at pd = 3, and at pd = 1 the match is by rank only. The scores
   are those the measured noise predicts; these runs do not isolate other
   effects of grouping.
4. **Wall-clock time.** We compare positions computed, steps and scores,
   not elapsed time. The two trainers are separate implementations (CUDA
   and PyTorch), and ours is the slower per position, so counting positions
   favours the trie. We made no tuned comparison of time to a given score,
   so we claim nothing about wall-clock speed beyond these counts.
5. **Shallow contexts.** At equal loss, trie schedules lag random batches
   only at the shortest contexts, because a unit's step gives a context the
   same weight however common it is. This accounts for about 0.03 of
   pd = 3's 0.48 nats.
6. **Character level only.** No experiment used a subword vocabulary. A
   larger vocabulary makes contexts recur less often at a given depth.
7. **Protocol.** Rolling windows give many predictions short contexts, which
   raises every score and, as §6.4 shows, can reverse a comparison with a
   count model. We report both rolling and fixed-window scores where it
   matters.



## 8 Conclusion

The factorization of §3 is exact, and it survives implementation: a trie
step replayed in PyTorch reproduces the CUDA trainer's gradient, and finite
differences match it to a ratio of 1.0000. Its three promises hold. The
trie evaluates each context once, applies each shared backward map once,
and its full gradient is free of sampling noise. In our measurements they
did not make training more efficient, because the trie's sharing is kept
only at the cost of step quality.

A context's occurrences share computation only inside a step. With $S$
steps a pass, every schedule keeps at least $\sum_v \max(N(v) - S, 0)$ of
the full trie's saving, and random batches keep a predictable amount above
that, which falls as steps are added. Partitions of the trie keep nearly
all of it at any step count we used, and all of it at pd = 1, but they do
so by grouping each context's occurrences into one step, in steps whose
sizes differ by orders of magnitude, and their steps are far noisier
estimates of the gradient than random batches. A partition's 12,675 steps
of 84 windows on average carry the error, and reach the score, of random
batches of one window. Sharing is opposed to the number of well-mixed
updates. The saving is
also bounded: 47.5% of the positions at $T = 16$ on Tiny Shakespeare and 6%
at $T = 128$. It grows only with the logarithm of the corpus, and for a
step of fixed size not at all. Where minibatch training works well,
between 1,463 and 8,279 steps a pass here, a trie over each random batch
saves 7–12% of the positions, before the cost of building it; we did not
measure what that is worth in time. Trained on its own subtrees, the
model's best score is 4.764 after 625 passes, a mark minibatch training
passes within two.

What the trie is, then, is the data. Within the window it is a sufficient
statistic, and its counts can be refined from a larger text, a gain that
carries over to minibatch training. The trie holds all the information that
training on windows can use; the open question is how well a model uses
it.

**Prefix sharing within a step.** The systems that share prefixes in
training today (§2) share within one optimizer step by construction: a
preference pair, a rollout group, or one task's tree of rollouts. Their
sharing is grouping in our sense. Where the method itself needs the group
in one step, as a DPO pair or a GRPO group does, the sharing costs nothing
the method had not already accepted. Where putting a whole tree into one
step is a choice, as in tree-structured fine-tuning or in packing rollouts,
§4.4 suggests it makes each step noisier than a random batch of the same
size when the branches' gradients are correlated. Those papers report
unchanged convergence, which fits a small cost at their scale. Our
measurements come from a far smaller model and do not say how large the
cost is there.

**Beyond this line.** This paper closes one line of research, the prefix
trie as a schedule for training. Several directions keep the trie at their
center as data, and none of them is a finding of this paper.

- **Counts as a store.** How far a much larger text's counts can go, when
  the small trie also lacks the larger text's deep contexts (§6.2).
- **Counts as a prior.** A count prior built from such a trie, kept at
  inference, with a neural model trained on what it leaves unexplained;
  this work is in progress and will be reported separately.
- **Building models from the tree.** Whether a model's weights can be
  constructed from the counts of its short suffixes (§6.3) rather than
  trained.
- **Targets beyond the next token.** The trie holds the distribution of
  every continuation, not only the next character (§6.2).
- **Information beyond the window.** Longer units, patterns with gaps, and
  the document's own history, which dynamic evaluation (Krause et al.,
  2018) uses by adapting the model to the text it is reading.

AGPT measured what the trie is worth as a way to train. These directions
ask what it is worth as data.



## References

- Chen, S. F., and Goodman, J. (1998). An empirical study of smoothing
  techniques for language modeling. Technical Report TR-10-98, Computer
  Science Group, Harvard University, Cambridge, MA.
- DeepSeek-AI (2024). DeepSeek-V3 technical report. arXiv:2412.19437.
- Gao, L., Tow, J., Abbasi, B., et al. (2024). The Language Model
  Evaluation Harness. Zenodo, v0.4.3. doi:10.5281/zenodo.12608602. (We use
  version 0.4.12, doi:10.5281/zenodo.20122284.)
- Gloeckle, F., Idrissi, B. Y., Rozière, B., Lopez-Paz, D., and Synnaeve,
  G. (2024). Better & faster large language models via multi-token
  prediction. ICML 2024, PMLR 235: 15706–15734. arXiv:2404.19737.
- Griewank, A., and Walther, A. (2008). Evaluating Derivatives: Principles
  and Techniques of Algorithmic Differentiation, 2nd edition. SIAM.
  doi:10.1137/1.9780898717761.
- Heafield, K. (2011). KenLM: Faster and smaller language model queries.
  Proceedings of the Sixth Workshop on Statistical Machine Translation,
  Edinburgh, pp. 187–197. ACL Anthology W11-2123.
- Hinton, G., Vinyals, O., and Dean, J. (2015). Distilling the knowledge in
  a neural network. NIPS 2014 Deep Learning Workshop. arXiv:1503.02531.
- Juravsky, J., Brown, B., Ehrlich, R., Fu, D. Y., Ré, C., and Mirhoseini,
  A. (2024). Hydragen: High-throughput LLM inference with shared prefixes.
  ES-FoMo II Workshop, ICML 2024. arXiv:2402.05099.
- Karpathy, A. (2015). char-rnn: Multi-layer recurrent neural networks
  (LSTM, GRU, RNN) for character-level language models in Torch. GitHub,
  https://github.com/karpathy/char-rnn (Tiny Shakespeare:
  data/tinyshakespeare/input.txt).
- Keskar, N. S., Mudigere, D., Nocedal, J., Smelyanskiy, M., and Tang,
  P. T. P. (2017). On large-batch training for deep learning:
  Generalization gap and sharp minima. ICLR 2017. arXiv:1609.04836.
- Khandelwal, U., Levy, O., Jurafsky, D., Zettlemoyer, L., and Lewis, M.
  (2020). Generalization through memorization: Nearest neighbor language
  models. ICLR 2020. arXiv:1911.00172.
- Kingma, D. P., and Ba, J. (2015). Adam: A method for stochastic
  optimization. ICLR 2015. arXiv:1412.6980.
- Kneser, R., and Ney, H. (1995). Improved backing-off for M-gram language
  modeling. ICASSP-95, vol. 1, pp. 181–184.
  doi:10.1109/ICASSP.1995.479394.
- Krause, B., Kahembwe, E., Murray, I., and Renals, S. (2018). Dynamic
  evaluation of neural sequence models. ICML 2018, PMLR 80: 2766–2775.
  arXiv:1709.07432.
- Li, P., Zhang, F., Sheng, G., et al. (2026). PrefixFlow: Training-time
  KV caching for schedule-level prefix reuse in LLM RL training. ACM SIGOPS
  ATC 2026. arXiv:2606.01143.
- Liu, D. C., and Nocedal, J. (1989). On the limited memory BFGS method for
  large scale optimization. Mathematical Programming 45(1–3): 503–528.
  doi:10.1007/BF01589116.
- Liu, J., Min, S., Zettlemoyer, L., Choi, Y., and Hajishirzi, H. (2024).
  Infini-gram: Scaling unbounded n-gram language models to a trillion
  tokens. COLM 2024. arXiv:2401.17377.
- Liu, Z., Yue, T., Tang, Y., et al. (2025). Prefix Grouper: Efficient GRPO
  training through shared-prefix forward. Technical report.
  arXiv:2506.05433.
- Manber, U., and Myers, G. (1993). Suffix arrays: A new method for on-line
  string searches. SIAM Journal on Computing 22(5): 935–948.
  doi:10.1137/0222058.
- McCandlish, S., Kaplan, J., Amodei, D., and the OpenAI Dota Team (2018).
  An empirical model of large-batch training. arXiv:1812.06162.
- Miller, G. A. (1955). Note on the bias of information estimates. In
  H. Quastler (Ed.), Information Theory in Psychology: Problems and
  Methods, pp. 95–100. Free Press.
  <!-- Pages from secondary citations only; the volume is verified. -->
- nostalgebraist (2020). interpreting GPT: the logit lens. LessWrong,
  31 August 2020.
  https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens
- Qi, W., Yan, Y., Gong, Y., et al. (2020). ProphetNet: Predicting future
  n-gram for sequence-to-sequence pre-training. Findings of EMNLP 2020,
  pp. 2401–2410. doi:10.18653/v1/2020.findings-emnlp.217.
- Rae, J. W., Potapenko, A., Jayakumar, S. M., Hillier, C., and Lillicrap,
  T. P. (2020). Compressive transformers for long-range sequence
  modelling. ICLR 2020. arXiv:1911.05507.
- Ron, D., Singer, Y., and Tishby, N. (1996). The power of amnesia:
  Learning probabilistic automata with variable memory length. Machine
  Learning 25(2–3): 117–149. doi:10.1023/A:1026490906255.
- Sathe, A., and Sarawagi, S. (2024). Efficient training of language
  models with compact and consistent next token distributions. Findings of
  ACL 2024, pp. 12051–12064. doi:10.18653/v1/2024.findings-acl.717.
- Schmidt, M., Le Roux, N., and Bach, F. (2017). Minimizing finite sums with
  the stochastic average gradient. Mathematical Programming 162(1–2):
  83–112. doi:10.1007/s10107-016-1030-6.
- Shareghi, E., Petri, M., Haffari, G., and Cohn, T. (2015). Compact,
  efficient and unlimited capacity: Language modeling with compressed
  suffix trees. EMNLP 2015, pp. 2409–2418. doi:10.18653/v1/D15-1288.
- Smith, S. L., Kindermans, P.-J., Ying, C., and Le, Q. V. (2018). Don't
  decay the learning rate, increase the batch size. ICLR 2018.
  arXiv:1711.00489.
- Su, J., Ahmed, M., Lu, Y., Pan, S., Bo, W., and Liu, Y. (2024).
  RoFormer: Enhanced transformer with rotary position embedding.
  Neurocomputing 568: 127063. doi:10.1016/j.neucom.2023.127063.
- Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). Attention is all you
  need. NeurIPS 2017. arXiv:1706.03762.
- Wang, F., and Hegde, S. (2024). Accelerating direct preference
  optimization with prefix sharing. NeurIPS 2024 Workshop on Fine-Tuning
  in Modern Machine Learning. arXiv:2410.20305.
- Wang, J., Wang, S., Cui, Y., et al. (2025). Tree Training: Accelerating
  agentic LLMs training via shared prefix reuse. arXiv:2511.00413.
- Willems, F. M. J., Shtarkov, Y. M., and Tjalkens, T. J. (1995). The
  context-tree weighting method: Basic properties. IEEE Transactions on
  Information Theory 41(3): 653–664. doi:10.1109/18.382012.
- Wood, F., Archambeau, C., Gasthaus, J., James, L., and Teh, Y. W. (2009).
  A stochastic memoizer for sequence data. ICML 2009, pp. 1129–1136.
  doi:10.1145/1553374.1553518.
- Wu, J., and Khudanpur, S. (2000). Efficient training methods for maximum
  entropy language modeling. ICSLP 2000, vol. 3, pp. 114–118.
  doi:10.21437/ICSLP.2000-491.
- Xiong, R., Yang, Y., He, D., et al. (2020). On layer normalization in the
  transformer architecture. ICML 2020, PMLR 119: 10524–10533.
  arXiv:2002.04745.
- Yin, D., Pananjady, A., Lam, M., Papailiopoulos, D., Ramchandran, K., and
  Bartlett, P. (2018). Gradient diversity: A key ingredient for scalable
  distributed learning. AISTATS 2018, PMLR 84: 1998–2007.
  arXiv:1706.05699.
- Zhan, Z., Deng, K., Wang, J., et al. (2025). KAT-Coder technical report.
  arXiv:2510.18779.
- Zhang, C., Kjellström, H., and Mandt, S. (2017). Determinantal point
  processes for mini-batch diversification. UAI 2017, PMLR R15: 281–290.
  arXiv:1705.00607.
- Zhang, J., Yang, Y., Yan, R., et al. (2026). AReaL-DTA: Dynamic tree
  attention for efficient reinforcement learning of large language models.
  ICML 2026. arXiv:2602.00482.
- Zheng, L., Yin, L., Xie, Z., et al. (2024). SGLang: Efficient execution
  of structured language model programs. NeurIPS 2024, pp. 62557–62583.
  arXiv:2312.07104.



## Appendix A: Memory engineering

**Radix compression.** A node with a single observed continuation adds no
branching, and a chain of such nodes can be stored as one multi-character
edge. Compression is lossless. At depth 32 on Tiny Shakespeare the radix
trie has 1.67M nodes for a 27M-node uncompressed trie. It does not reduce
the total edge length, however, which equals the uncompressed node count
and sets the key–value cache.

**Per-subtree key–value cache.** The cache for the whole trie is
$\text{edge characters} \times d_\text{model} \times 2 \times
n_\text{layers} \times$ bytes per value: 27.6 GB at depth 32. Attention at a
position reaches only its ancestors, so subtrees under different root
children share no positions, and the cache can be allocated for one subtree
at a time: run forward and backward over the subtree, step, free the
cache. At depth 32 the largest subtree, under the space character, needs
4.0 GB.

**Deeper partitions.** Splitting each root child's subtree by the second
character gives 1,465 subtrees at depth 32, with a peak cache of 677 MB.
Each subtree carries its own ancestor chain, so subtrees need no
coordination and can be trained in parallel. The same split applies at any
depth. Finer partitions mean more steps a pass, and §4 gives their cost in
sharing.

**Pruning.** At large depth most paths near the depth cap occur once.
Dropping edges with mass below a threshold beyond a minimum depth removes
only tails, since mass does not increase with depth. At depth 32, mass ≥ 2
beyond depth 4 shrinks the trie from 27M to 1.17M edge characters. Its
effect on quality was not measured under §5.1's protocol.

**Data structure.** The radix trie is a reference implementation. For large
subword corpora, a suffix array with its LCP array stores all contexts in
$O(n)$ space independent of depth and enumerates branching events without
building the trie (Manber and Myers, 1993).



## Appendix B: The record

Each result has a directory under `rnd/` in the repository, with its
configurations, per-run provenance and results.

| Section | Directory |
|---|---|
| §5.2 | `one-pass-gap`, `gradient-population` (Experiment 8), `exact-build-speed` |
| §5.3 | `one-pass-gap` |
| §5.4 | `context-tree-orientation` |
| §4, §5.5–5.7 | `sharing-vs-updates`; the partitions' units and positions (§3.4, §4.2) `one-pass-gap` (`v2_units/`) |
| §5.1 (protocol) | `partition-depth-rerun` |
| §5.8 | `gradient-population` (Experiments 6–8) |
| §5.9 | `noise-cadence`, `trie-growth` |
| §6.2 | `one-pass-gap`, `refined-trie-counts`, `doped-counts-depth16` |
| §6.3 | `tree-in-weights` |
| §6.4 | `kn-canonical`, `layers-per-depth`, `sampled-node-phase-rope` |


## Appendix C: Numbers behind the figures

**Table C1.** Byte perplexity after one pass over the training text.

| Steps a pass | Trie units | Trie units, one pass | Random batches, same steps |
|---:|---|---:|---:|
| 65 | pd = 1 | 15.73 | 12.56 |
| 1,463 | pd = 2 | 9.65 | 5.18 |
| 12,675 | pd = 3 | 7.81 | 4.83 |
| 58,721 | pd = 4 | 6.74 | — |

**Table C2.** The cost of grouping, d64/L2 attention model, $T = 16$.

| Passes | Suffix-tree groups − prefix-trie groups | Prefix-trie groups − random windows |
|---:|---:|---:|
| 1 | +0.91 | +0.09 |
| 2 | +0.79 | +0.28 |
| 4 | +0.67 | +0.19 |
| 8 | +0.60 | +0.06 |
| 16 | +0.59 | −0.02 |
| 32 | — | −0.06 |

**Table C3.** Sharing kept, as a share of the full trie's saving.

| Steps a pass | Floor | Random batches | Positions saved by random batches | Contexts seen more than $S$ times |
|---:|---:|---:|---:|---:|
| 65 | 46.1% | 52.6% | 25.0% | 13,040 |
| 518 | 28.2% | 33.5% | 15.9% | 1,067 |
| 1,463 | 21.2% | 25.7% | 12.2% | 371 |
| 8,279 | 10.7% | 14.5% | 6.9% | 51 |
| 12,675 | 8.5% | 12.2% | 5.8% | 31 |
| 65,000 | 1.5% | 4.8% | 2.3% | 2 |

Grouped schedules in Figure 4, sharing kept: partitions at pd = 1 (65 steps
a pass) 100% and at pd = 3 (12,675 steps) 99.7%, 23,822 positions more than
the full trie, both from the trainer's unit logs; packed schedules at
12,675 steps 97%, 88% and 65% (9.18M, 9.90M and 11.71M positions a pass).

**Table C4.** Positions saved by window length, Tiny Shakespeare.

| Window $T$ | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|
| Full trie | 47.5% | 24.1% | 12.0% | 6.0% |
| Random batches of 84 windows | 5.8% | 2.9% | 1.4% | 0.7% |
| Random batches of 4,096 windows | 18.6% | 9.3% | 4.7% | 2.3% |

**Table C5.** Positions saved by corpus size, first 1M–30M characters of a
PG-19 split.

| Characters | 1M | 3M | 10M | 30M |
|---|---:|---:|---:|---:|
| Full trie, $T = 16$ | 46.3% | 51.8% | 57.8% | 63.3% |
| Full trie, $T = 32$ | 23.5% | 26.6% | 29.6% | 32.8% |
| Random batches of 84 windows, $T = 16$ | 6.3% | 6.3% | 6.4% | 6.3% |
| Windows whose first 24 characters occur elsewhere | 1% | 2% | 1% | 2% |

**Table C6.** Packed schedules and pd = 3 as equivalent random batches.

| Schedule | One-pass score | Equivalent windows a step | Implied $d_\text{eff}$ |
|---|---:|---:|---:|
| 65% kept | 5.387 | 14.8 | 5.7 |
| 88% kept | 5.864 | 6.7 | 12.5 |
| 97% kept | 6.341 | 3.8 | 22 |
| pd = 3 | 7.81 | 1.1 | 76 |

Random windows at 12,675 steps a pass, best learning rate: 4.827, 4.997,
5.253, 5.534, 6.107, 6.969 and 7.938 with 84, 42, 21, 10, 5, 2 and 1
windows a step.
