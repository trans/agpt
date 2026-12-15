# Prefix-Trie Factorization of Autoregressive Gradient Descent

**Author:** Thomas Sawyer &nbsp; `transfire@gmail.com`
**Status:** working draft (rough), revised 2026-11-30 &nbsp; · &nbsp; first preprint v1.0, 2026-04-19

> This file is the drafting document for the paper. The final draft will be
> written as a separate document.
**Code:** https://github.com/trans/agpt



## Abstract

Autoregressive language-model training draws windows from a corpus and
treats each as an independent example. Within a window of $T$ tokens,
however, the objective depends on the corpus only through its prefix
counts. We reformulate training over a prefix trie of the corpus, in which
every distinct prefix appears once. We show that the gradient factorizes
through shared prefixes (§5): the trie gradient equals the count-weighted
sum of window gradients exactly. We describe an implementation for a
character-level transformer, verify it to finite-difference precision, and
measure what the factorization buys.

It does not buy faster training. The sharing the trie exploits exists only
among a context's occurrences inside one optimizer step, so it is opposed
to the number of updates a pass makes.
- **Formulas.** We give the sharing that random batches keep and the floor
  every schedule keeps, both in terms of the corpus's count spectrum, and
  they predict measured costs to 0.1%. The full trie keeps all the sharing
  only by being full-batch gradient descent.
- **A bound.** On Tiny Shakespeare the full trie saves 47% of positions at
  $T = 16$ and 6% at $T = 128$. A larger corpus raises this only
  logarithmically.
- **A cost.** Schedules that keep more sharing than random batches pay in
  step noise, 2.4 to 37 times that of random batches of the same size.
  Their scores equal those of random batches with that many times fewer
  windows a step.

Where training works well, the trie saves 7–12% of positions. What remains
is the trie as data. It is a sufficient statistic of the window objective,
and a compact store of counts that can be refined from a larger text. In
its suffix-tree form, it is also the structure a trained model comes to
represent. We close with the research directions that grew from this line.



## 1. Introduction

Modern autoregressive language models are trained by optimizing next-token prediction over large corpora using sliding token windows. While effective, this training paradigm introduces significant redundancy: identical prefixes are recomputed repeatedly across overlapping windows, and gradient contributions from shared contexts are accumulated independently.

This redundancy is structural rather than incidental. Natural language exhibits strong prefix reuse, where many sequences share common initial segments before diverging. However, standard training methods fail to exploit this structure explicitly.

In this work, we show that autoregressive training admits a reformulation over a **prefix trie representation** of the corpus. In this formulation, shared prefixes are represented once, and gradient computation factorizes by commuting aggregation with the chain rule. This yields a mathematically equivalent training objective in which redundant prefix transformations are eliminated and gradient contributions are aggregated at shared nodes.

The resulting formulation exposes a different computational structure for training, in which updates are organized over a directed acyclic graph of prefixes rather than a multiset of independent token sequences.

We develop the formulation and then test it. §2–9 give the factorization and what it implies for computation, and §10 describes the implementation. §11 reports measurements on a small character-level model under a standard evaluation protocol. The formulation is exact in practice. The sharing it exploits, however, is opposed to the number of updates, bounded in depth, and costly to keep. §12 lists limitations and §13 the contributions. §14 concludes, and §15 describes the work that grew from this line.



## 2. From Sequences to Prefix Trie

Let a corpus be represented as a collection of token sequences. Instead of treating each sequence independently, we construct a prefix trie $\mathcal{T}$, where each node $p \in \mathcal{T}$ represents a unique prefix.

For each node $p$, define:

- $n(p,x)$: the number of times token $x$ follows prefix $p$
- $N_p = \sum_x n(p,x)$: the total number of continuations

Model recurrence:

$$
h_{p \cdot x} = f_\theta(h_p, x)
$$

Training objective:

$$
L = -\sum_{p \in \mathcal{T}} \sum_x n(p,x)\log \pi_\theta(x \mid h_p)
$$

This objective is equivalent to standard next-token training, but expressed over **unique prefixes** rather than token positions.



## 3. Gradient at a Node (Local Form)

Define the error at node $p$:

$$
e_{p,x} = \pi_{p,x} N_p - n_{p,x}
$$

Local gradient:

$$
g_p^{\text{local}} = \sum_x e_{p,x} W_x
$$

This represents the discrepancy between predicted and empirical next-token distributions at the node.



## 4. Recursive Backpropagation over the Trie

Gradients propagate through the trie as:

$$
G_p = g_p^{\text{local}} + \sum_x J_{p\to p\cdot x} \cdot G_{p\cdot x}
$$

where:

$$
J_{p\to p\cdot x} = \frac{\partial h_{p\cdot x}}{\partial h_p}
$$

This defines a backward pass over a **shared prefix DAG**, rather than independent sequences.



## 5. Core Identity: Gradient Factorization over the Prefix Trie

This section presents the central structural result underlying the prefix-trie formulation of autoregressive training. It formalizes how gradient computation over repeated token sequences can be factorized by exploiting shared prefix structure.



### 5.1 Setup

Let $p \in \mathcal{T}$ be a prefix node in the trie.

Let:
- $h_p$ denote the hidden state at node $p$
- $p \cdot x$ denote extension of prefix $p$ by token $x$
- $s$ index suffix paths descending from $p$
- $g_s$ denote the gradient contribution to $\frac{\partial L}{\partial h_{p'}}$ arising from a suffix path $s$

Define the **prefix Jacobian**:

$$
J_p := \prod_{k \in \text{prefix}(p)} \frac{\partial h_{k+1}}{\partial h_k}
$$

This represents the total derivative mapping from the root state $h_\epsilon$ to the state $h_p$, or more generally from any ancestor to $h_p$ depending on context.



### 5.2 Per-Path Gradient Formulation

In the standard (sequence-based) formulation, the total gradient at prefix $p$ is expressed as a sum over all suffix paths:

$$\frac{\partial L}{\partial h_p} = \sum_{s \in \text{subtree}(p)} \left( J_p \cdot g_s \right)$$

Here, each suffix path contributes independently, and the shared prefix Jacobian $J_p$ is applied repeatedly.



### 5.3 Aggregated Gradient Formulation

In the trie formulation, suffix contributions are first aggregated:

$$G_{\text{suffix}}(p) := \sum_{s \in \text{subtree}(p)} g_s$$

The total gradient is then:

$$\frac{\partial L}{\partial h_p} = J_p \cdot G_{\text{suffix}}(p)$$



### 5.4 Core Identity

Combining the above expressions yields the fundamental identity:

$$\boxed{J_p \cdot \left(\sum_{s} g_s\right) = \sum_{s} \left(J_p \cdot g_s\right)}$$

This follows from linearity of multiplication over summation, but its implications are structural in the context of gradient computation.



### 5.5 Interpretation

The identity shows that:

- Gradient accumulation over suffixes **commutes** with application of the shared prefix Jacobian
- Shared prefix transformations can be applied **once per node**, rather than once per path
- The trie formulation is mathematically equivalent to the standard formulation, but computationally factorized

Thus:

- Right-hand side corresponds to **standard training**, where each sequence contributes independently
- Left-hand side corresponds to **trie training**, where contributions are aggregated before transformation



### 5.6 Consequence: Factorization of Gradient Flow

The identity implies that gradient computation can be reorganized as:

- aggregate suffix gradients at each node
- apply shared prefix transformations once

This yields the recursive form:

$$\frac{\partial L}{\partial h_p} = J_p \cdot \left(\sum_{s \in \text{subtree}(p)} g_s\right)$$

which replaces:

$$\sum_{s} \left(J_p \cdot g_s\right)$$



### 5.7 Significance

Although algebraically simple, this identity enables:

- elimination of redundant Jacobian applications
- aggregation of gradient signal prior to transformation
- restructuring of training as computation over a shared prefix DAG

This constitutes the core mechanism by which the prefix-trie formulation achieves:

- reduced computational complexity
- improved gradient efficiency
- lower-variance updates



### 5.8 Summary

The central result of this section is:

> The chain rule is compatible with aggregation over shared prefix structure, allowing gradient computation to be factorized over the prefix trie.

This identity provides the mathematical foundation for the trie-based reformulation of autoregressive training.


## 6. Computational Implications and Complexity

This section translates the gradient factorization identity established in Section 5 into concrete computational and statistical consequences. The prefix-trie formulation reorganizes training from a path-based process into a node-based computation, eliminating redundancy and concentrating gradient signal.



### 6.1 Redundant Computation in Sequence-Based Training

In the standard sequence-based formulation, training proceeds over token positions. Each occurrence of a prefix is treated independently, even when identical prefixes appear multiple times across the corpus.

As a result:

- identical prefix states are recomputed repeatedly
- identical Jacobians are applied multiple times
- gradient contributions are accumulated independently per occurrence

This implicitly expands the prefix structure of the corpus into a multiset of paths, duplicating shared computation.



### 6.2 Trie Factorization as Common Subexpression Elimination

The prefix-trie formulation collapses identical prefixes into single nodes. Computation is performed once per unique prefix and reused across all occurrences.

This is analogous to:

- common subexpression elimination in compilers
- dynamic programming over shared subproblems
- evaluation of a directed acyclic graph (DAG)

Key observation:

> The corpus induces a computation graph with shared structure, and the trie formulation evaluates this graph directly.



### 6.3 Complexity Shift

Let:

- $T$ denote the total number of token occurrences in the corpus
- $P$ denote the number of unique prefixes

Then:

- Standard training complexity scales with $O(T)$
- Trie-based training scales with $O(P)$

In realistic corpora:

$$
P \ll T
$$

due to repeated prefixes across sequences.

Thus, the trie formulation reduces the number of distinct forward and backward computations required.

*Measured (§11.6):* the reduction is real but bounded. On Tiny Shakespeare the full trie saves 47% of the positions for windows of 16 characters and 6% for 128. Deep contexts rarely repeat, so the number of positions saved stops growing with the window, and its share falls about as $1/T$.



### 6.4 Gradient Efficiency

From Section 5, the gradient at a prefix node can be written as:

$$\frac{\partial L}{\partial h_p} = J_p \cdot \left(\sum_{s \in \text{subtree}(p)} g_s\right)$$

Rather than applying the prefix Jacobian $J_p$ separately for each suffix path, the trie formulation aggregates suffix gradients first.

Consequences:

- a single Jacobian application per prefix
- larger, aggregated gradient signals
- elimination of repeated transformation of identical contributions

This results in effectively larger gradient steps per update.



### 6.5 Variance Reduction

In sequence-based training:

- gradient estimates are computed per occurrence
- updates are stochastic and high variance

In trie-based training:

- gradient contributions are aggregated over all occurrences of a prefix
- updates reflect full empirical counts at that node

Thus:

- gradient variance is reduced
- updates are more stable
- convergence may require fewer iterations

Each prefix update incorporates all observed continuations simultaneously.

*Measured (§11.7–11.9):* this holds for the full trie, whose gradient is exact. A bounded subtrie is a different case. Its occurrences of a context all fall in one step instead of being spread over the pass, so its step is a noisier estimate of the full gradient than a random batch of the same size: 2.4 to 37 times noisier in our measurements. Fewer iterations do not mean less compute either, since the full trie takes one iteration per pass.



### 6.6 Memory–Compute Tradeoff

The trie formulation introduces additional memory requirements:

- storage of prefix nodes
- storage of hidden states per prefix

Memory scales with $P$, the number of unique prefixes.

However:

- compute is reduced due to shared evaluation
- repeated forward and backward passes are eliminated
- reuse of prefix states increases efficiency

This represents a tradeoff between memory usage and computational cost.



### 6.7 Summary

The prefix-trie formulation transforms training from a path-based computation to a node-based computation.

This yields:

- elimination of redundant forward and backward passes
- factorization of shared Jacobians
- aggregation of gradient signal prior to transformation
- reduced computational complexity
- improved gradient efficiency and stability

In combination with the identity established in Section 5, these properties form the basis for accelerated and structurally simplified training of autoregressive language models.



## 7. Training Regimes

The prefix-trie formulation admits multiple valid training procedures depending on how the computation graph is partitioned.

### 7.1 Full-Trie Training

A full traversal of the trie computes the exact gradient of the objective:

- forward pass over all nodes  
- backward pass over entire trie  
- single update  

This corresponds to full-batch gradient descent.



### 7.2 Bounded Subtrie Training

In practice, updates can be performed over **bounded subtries**:

- select a subset of roots  
- include all descendants up to depth $d$  
- compute forward and backward over this subgraph  
- update once per subtrie  

This preserves gradient consistency within each subgraph while allowing multiple updates per epoch.

*Measured (§11.3, §11.4, §11.7):* the consistency costs step noise. Grouping each step by a shared prefix makes it a less varied sample of the corpus than a random batch. How much less depends on which end of the context the step shares: the oldest characters, as here, cost little; the newest would cost a great deal (§11.4).



### 7.3 Truncated (Local-Depth) Training

To reduce computational cost, gradient propagation can be truncated:

- reuse cached prefix states  
- compute forward only for current depth  
- backpropagate only through current-depth operations  

This is analogous to truncated BPTT in recurrent models and provides a practical tradeoff between accuracy and efficiency.



## 8. Systems Considerations

The efficiency of the prefix-trie formulation depends heavily on implementation.

### 8.1 Attention Bottleneck

While projections and feedforward layers can be batched across nodes, attention depends on prefix history and is often implemented per node. This can dominate runtime if not optimized.

### 8.2 Prefix Structure

The trie naturally decomposes into:

- **branching regions**, where multiple continuations exist  
- **unary chains**, where no further sharing occurs  

This structure suggests hybrid execution strategies.



### 8.3 KV Reconstruction

Naïve implementations reconstruct key-value histories per node, leading to repeated work. Incremental propagation and prefix-based storage reduce this cost.



### 8.4 Batching Strategies

Efficient implementations batch operations across nodes sharing prefixes, while treating unary chains as contiguous sequences.



### 8.5 Implementation Sensitivity

Performance depends strongly on:

- attention scheduling  
- memory layout  
- device synchronization  

Thus, computational advantages of the formulation are contingent on system-level design.



## 9. Structural Extensions

The trie representation exposes structural information unavailable in window-based training.

### 9.1 Entropy-Based Weighting

Each node has an empirical entropy:

$$
H(p) = -\sum_x q(x|p)\log q(x|p)
$$

Loss can be weighted:

$$
L_p^{weighted} = (1 + \lambda H(p)) \cdot L_p
$$

This emphasizes ambiguous contexts and reduces overtraining on deterministic chains.



### 9.2 Branching-Aware Learning

Nodes with higher branching factors represent more diverse futures and may warrant stronger gradient signal.



These extensions are optional and do not alter the core formulation.



## 10. Implementation and Memory Scaling

The factorization of §5 and the bounded-subtrie regime of §7.2 determine
what the optimizer must see. This section documents what it took to
make that regime run on commodity hardware.

### 10.1 Radix compression

Build a character-level prefix trie of the corpus to depth d. Every
branching endpoint (≥ 2 distinct next-tokens observed) is a training
example; every unary chain (exactly one next-token observed) contributes
no training signal and can be collapsed into a single multi-character
edge. The resulting **radix trie** stores:

```
radix_id, parent_radix_id, first_char_depth,
edge_len L, edge_tokens[L],
edge_mass (prefix count at head of edge),
entries[] (next-token counts at endpoint)
```

Radix compression is lossless: the expanded character sequence is
identical to the original trie. At d=32 on Shakespeare, the radix trie
has 1.67M nodes representing a 27M-node uncompressed leveled trie — a
**16.2× reduction in node count**. However, radix compression preserves
`total_edge_chars` (the sum over edges of their lengths equals the
original trie's node count), which is what bounds the KV-cache budget
at training time.

### 10.2 Per-subtree KV-cache allocation

A transformer's K/V cache must cover every character position attended
to by any query. The global cache size for the whole trie is:

```
KV_bytes = total_edge_chars × d_model × 2 (K+V) × n_layers × bytes
```

At Shakespeare d=32: 27M × 64 × 2 × 2 × 4 B = 27.6 GB. This exceeds the
15 GB RAM + 15 GB swap available on the commodity workstation used for
these experiments.

The per-subtree insight: attention at a query position only reaches
that position's *ancestors*. Different root-child subtrees share no
character positions — the 'A'-tree and the 'B'-tree never look at each
other's KV slots. So the KV cache can be **scoped to one subtree at a
time**: allocate KV sized to the current subtree's `total_edge_chars`,
run forward-backward over that subtree, take one optimizer step, free
the KV, move on.

At Shakespeare d=32, peak per-subtree KV drops from 27.6 GB (global) to
**4.0 GB** (largest subtree, rc=' ') — a 6.9× reduction that brings
training within the hardware budget.

### 10.3 Bigram subtree partition

The unigram per-subtree scheme bottlenecks on the largest root-child.
In Shakespeare that is the space character, responsible for ~30% of
corpus occurrences. At d=48+ the space subtree alone would exceed
available RAM.

**Bigram partitioning** splits each root-child subtree by the second
character of the path. For vocabulary size V, there are up to V²
partitions. At Shakespeare d=32 this produces 1,465 bigram subtrees
(vs. 65 unigram), with peak per-subtree KV 677 MB (vs. 4 GB unigram
— a further 6× reduction).

Each bigram subtree is self-contained (it carries its own ancestor
chain for every endpoint in it), so no cross-subtree coordination is
required at training time — bigram partitioning is trivially
parallelizable across a cluster. The extension to trigram and beyond
is the same pattern applied recursively.

### 10.4 Auto-LR scaling across granularities

More, smaller subtrees means more optimizer steps per pass over the
data. Naive `lr` at bigram granularity overshoots, because the product
`lr × steps_per_super_epoch` is approximately invariant at a fixed
depth (a well-calibrated per-step update magnitude does not change when
you split the batch finer). We therefore scale:

```
lr_effective = base_lr × (REFERENCE_STEPS / steps_per_super_epoch)
```

with REFERENCE_STEPS = 65 (calibrated at unigram d=16). This lets a
single `base_lr = 3e-3` hold across unigram, bigram, and deeper
partitions without per-config retuning. Empirically, bigram d=32 with
auto-LR reaches PPL 13.30 in one super-epoch, essentially matching
unigram's 13.17 (legacy fixed-window PPL from the first revision, not
re-measured under §11's protocol).

### 10.5 Frequency-based pruning

At large d, the majority of paths near the depth cap have prefix mass 1
(appear exactly once in the corpus) and contribute negligible gradient
signal under count-weighted loss. A `(min_mass, min_depth)` threshold
drops these paths at trie-build time:

```
if edge_mass < min_mass and first_char_depth >= min_depth: drop
```

Because corpus-path mass is monotonically non-increasing with depth,
this operation only prunes tails — never mid-trie branches that lead to
high-mass paths deeper down. At Shakespeare d=32 with `min_mass=2,
min_depth=4`, the trie shrinks from 27M to 1.17M edge chars (23×
reduction), peak per-subtree KV from 4 GB to 175 MB. The quality cost
is 3 PPL on this corpus (legacy measurement); at billion-token scale the long tail of
mass=1 paths is closer to noise, and the tradeoff should improve.

### 10.6 Data-structure note

The radix trie in this paper is a reference implementation. For
billion-token BPE corpora, a suffix array + LCP gives O(N) storage
(8 bytes/token, depth-independent) and enables streaming enumeration
of branching events without ever materializing the trie. The radix
implementation's virtue is that it fits comfortably alongside existing
transformer training code; the SA-based implementation is the natural
step for scaling the framework to larger corpora.



## 11. Empirical Findings

The first revision's empirical section was withdrawn because its
evaluator gave every prediction a full fixed window of context (§11.1).
This section replaces it. Each part names the record in the repository's
`rnd/` directory that holds its runs, configurations and results.

### 11.1 Setup and protocol

- **Model.** A character-level transformer: $d_\text{model} = 64$, 2
  layers, 4 heads, $d_\text{ff} = 256$, RoPE, pre-LayerNorm and an untied
  output head, 108,481 parameters.
- **Data.** Tiny Shakespeare (1,115,394 characters) with a fixed held-out
  split: 10 chunks of 5,576 characters sampled across the text (5%, seed
  42), the rest for training. Windows are $T = 16$ characters unless
  stated, one for every start position. That gives $W = 1{,}059{,}617$
  windows and $P = WT = 16{,}953{,}872$ predictions a pass, over
  $V = 8{,}902{,}737$ distinct contexts. Some experiments use splits of
  PG-19 (Rae et al., 2020).
- **Metric.** Byte perplexity from lm-evaluation-harness's
  `loglikelihood_rolling` on the held-out chunks, scored chunk by chunk.
  This is the canonical byte PPL. Rolling windows are disjoint blocks of
  $T$ characters, so a prediction has anywhere from 1 to $T$ characters
  of context. That is why these
  numbers are higher than the first revision's: checkpoints that scored
  3.82 with a fixed 32-character window score 4.89–4.95 here
  (`rnd/partition-depth-rerun`).
- **Trainers.** The trie trainer (CUDA) and a minibatch trainer of the
  same model, both with Adam unless stated. "pd = $k$" is the partition
  depth: a pass takes one step for each subtree rooted at depth $k$, which
  is 65 steps at pd=1, 1,463 at pd=2 and 12,675 at pd=3.
- **Seeds.** Most comparisons use one seed. Where more were run, their
  spread is given.

### 11.2 The implementation is exact

- With an fp32 cache and TF32 off, the trie trainer's per-unit gradients
  match a float64 PyTorch transformer as closely as float32 PyTorch does.
  Replays with the trainer's units, order and events reproduce its runs
  within 0.4% (`rnd/one-pass-gap`).
- Two defects had to be fixed first.
  - **The ancestor gradient.** Attention reads ancestors' keys and values
    from the cache, and the gradient through them at first reached only
    $W_k$ and $W_v$. A second pass over internal nodes, deepest first,
    completes it at +18% time. After the fix, finite-difference checks
    give a ratio of 1.0000; before it, the gradient was 35° off at one
    checkpoint (`rnd/gradient-population`, Experiment 8).
  - **Missing barriers** in shared CUDA reductions corrupted about 0.3% of
    per-query losses, by up to 20×.
- A bf16 cache and TF32 matrix products put 1–4% errors into unit
  gradients, up to 67% in some small units. At this size they buy no
  measurable speed, so full precision is the default
  (`rnd/exact-build-speed`).

The equivalence of §5 therefore holds in practice. The comparisons below
are between schedules, not implementations.

### 11.3 Trie training against minibatch training

One pass over the training text (`rnd/one-pass-gap`):

| Steps a pass | Trie units | Trie units, one pass | Random batches, same step count |
|---:|---|---:|---:|
| 65 | pd=1 | 15.73 | 12.56 |
| 1,463 | pd=2 | 9.65 | 5.18 |
| 12,675 | pd=3 | 7.81 | 4.83 |
| 58,721 | pd=4 | 6.74 | — |

- **More updates help trie training a lot.** Random batches with the same
  number of updates do much better still.
- **Two sources of pd=3's gap.** About half (0.27 of 0.48 nats) comes from
  the units' unequal sizes; random windows in batches of pd=3's sizes score
  6.33. The rest comes from grouping each step by a shared prefix.
- **Over many passes the gap narrows but does not close.** The trie
  trainer's best on record is 4.764, after 625 passes at pd=1. Minibatch
  training passes that in two passes (4.66).
- **Averaging stored gradients does not recover the variety.** SAG
  (Schmidt et al., 2017) on pd=1's units scores 24.94 after one pass and
  14.49 after eight, against 15.73 and 8.71. The stored gradients are a
  pass old, and under Adam they point uphill on half the steps.
- **Which tree the units come from matters** (§11.4).

### 11.4 Which tree the units come from

We long expected partitioned trie training to suffer from the order of its
data. If each step held contexts grouped by what predicts their targets,
it would act like an unshuffled minibatch sorted by target. The trie
trainer never showed this clearly. The reason is its orientation, which
was not chosen with this in mind (`rnd/context-tree-orientation`).

- **Two trees, one objective.** The prefix trie roots each context at its
  oldest character, the suffix tree at its newest. Both hold the same
  contexts with the same counts, so the loss and its full gradient are the
  same (§5), and at pd=0 the choice is bookkeeping. They differ in how a
  partitioned pass groups contexts into steps. A pd=1 step of the prefix
  trie holds every context that starts with one character. A pd=1 step of
  the suffix tree holds every context that ends with one, so all its
  targets follow the same character.
- **The oldest character says the least about the target.** Target skew,
  the event-weighted mean KL of a step's targets from the corpus's, is
  0.861 nats for suffix-tree units at any depth (the mutual information of
  adjacent characters). It is 0.090 for prefix-trie units at $T = 8$ and
  0.033 at $T = 16$, and 0.0001–0.0002 for random windows in batches of the
  same sizes.
- **The grouping is the cause.** A control without the tree trains the
  same model on the same contexts and changes only how they are grouped
  into steps: 65 a pass, in a new order each pass. For the d64/L2
  attention model at $T = 16$ (canonical byte PPL, differences in nats,
  each arm at its best rate):

| Passes | Suffix-tree groups − prefix-trie groups | Prefix-trie groups − random windows |
|---:|---:|---:|
| 1 | +0.91 | +0.09 |
| 2 | +0.79 | +0.28 |
| 4 | +0.67 | +0.19 |
| 8 | +0.60 | +0.06 |
| 16 | +0.59 | −0.02 |
| 32 | — | −0.06 |

The random windows come in batches of the prefix-trie units' sizes. A
second order seed moves each arm by up to 0.09 nats (prefix-trie groups),
0.06 (random windows) and 0.18 (suffix-tree groups). With a GRU at $T = 8$
(diagnostic evaluation), the grouping accounts for about two thirds of
the suffix tree's pd=1 penalty and the GRU's reading direction for the
rest.

- **The prefix trie's own cost comes early.** Prefix-trie groups trail
  random windows by 0.09–0.28 nats in the first four passes and are level
  from pass 16. The GRU showed the same pattern: 0.13 nats behind after
  3 epochs, level from epoch 30. One-pass training sits where the cost is
  largest. The trie trainer at pd=1 trails random windows in batches of
  its unit sizes by 0.150 nats after one pass (15.73 against 13.54,
  `rnd/one-pass-gap`). The order in which units are visited matters less:
  a fixed order costs pd=3 0.024 nats after one pass (8.00 against 7.81
  shuffled).
- **Aggregation softens the sort.** Three observations point this way;
  none is a designed test.
  - Deeper tries mix their prefix units better (skew 0.090 at $T = 8$,
    0.033 at $T = 16$). A prefix unit's targets lie 1 to $T$ characters
    after its root character, and the farther ones depend on it less. A
    suffix unit's targets all sit right after its root character, so depth
    does not dilute them.
  - Finer partitions cost more. Against random windows in batches of the
    same sizes, grouping costs 0.150 nats after one pass at pd=1 (65
    units) and 0.21 at pd=3 (12,675 units, each sharing its three oldest
    characters).
  - The cost fades with training (above).

  Not measured: how much one unit's step undoes the others', suffix-tree
  units at pd=2–3, and the skew of pd=2–3 units.
- **Two roles.** The trained model's representation is the suffix tree
  (§11.12): windows that share their newest characters get nearly the same
  state. The prefix trie is the right tree to train on for the opposite
  reason. Grouping by the characters that matter least keeps each step's
  targets mixed.

### 11.5 Sharing is opposed to update count

The trie trainer computes a context once in each step that holds it. A
context $v$ is a window prefix of length 1 to $T$, and $N(v)$ is the number
of windows that start with it, so $\sum_v N(v) = P$. If a schedule's $S$
steps hold $v$ in $D(v)$ of them, the pass computes
$C = \sum_v D(v)$ positions and keeps $P - C$ of the sharing. The full
trie ($S = 1$) keeps $P - V$, 47.5% of the positions
(`rnd/sharing-vs-updates`).

**The floor.** A context cannot be split over more steps than it has
occurrences, or than there are steps: $D(v) \le \min(N(v), S)$. So every
schedule with $S$ steps keeps at least

$$
\sigma_\text{floor}(S) = \sum_v \max(N(v) - S, 0).
$$

One more step a pass lowers the floor by the number of contexts seen more
than $S$ times.

**Random batches.** A context's occurrences land in a step with
probability $1/S$ each, so

$$
\mathbb{E}\,D(v) = S\left(1 - (1 - 1/S)^{N(v)}\right).
$$

From the counts alone this predicts the plans' measured costs to 0.1%:
12.721M positions against 12.72M at 65 steps, 14.886M against 14.89M at
1,463, and 15.974M against 15.98M at 12,675. Each added step gives up
about the expected number of contexts one step holds twice or more.

| Steps a pass | Floor | Random batches | Positions saved by random batches | Contexts seen more than $S$ times |
|---:|---:|---:|---:|---:|
| 65 | 46.1% | 52.6% | 25.0% | 13,040 |
| 518 | 28.2% | 33.5% | 15.9% | 1,067 |
| 1,463 | 21.2% | 25.7% | 12.2% | 371 |
| 8,279 | 10.7% | 14.5% | 6.9% | 51 |
| 12,675 | 8.5% | 12.2% | 5.8% | 31 |
| 65,000 | 1.5% | 4.8% | 2.3% | 2 |

The floor and random-batch columns are shares of the full trie's saving.
Random batches sit 4–7 points above the floor, from chance clumps of
rarer contexts. Most of what they keep comes from the few contexts seen
more than $S$ times.

### 11.6 How much sharing there is

**By window length.** On Tiny Shakespeare
(`rnd/sharing-vs-updates/depth_t128.py`):

| Window $T$ | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|
| Full trie, positions saved | 47.5% | 24.1% | 12.0% | 6.0% |
| Random batches of 84 windows | 5.8% | 2.9% | 1.4% | 0.7% |
| Random batches of 4,096 windows | 18.6% | 9.3% | 4.7% | 2.3% |

The saving sits in shallow depths: depths 1–4 hold 13% of it each, depth
8 holds 6%, depth 12 1.4% and depth 16 0.4%. The number of positions saved
therefore stops growing past about 16 characters, and its share falls as
$1/T$.

**By corpus size.** On the first 1M to 30M characters of a PG-19 split at
$T = 16$ (`rnd/sharing-vs-updates`, §5):

| Characters | 1M | 3M | 10M | 30M |
|---|---:|---:|---:|---:|
| Full trie, $T = 16$ | 46.3% | 51.8% | 57.8% | 63.3% |
| Full trie, $T = 32$ | 23.5% | 26.6% | 29.6% | 32.8% |
| Random batches of 84 windows, $T = 16$ | 6.3% | 6.3% | 6.4% | 6.3% |
| Windows whose first 24 characters occur elsewhere | 1% | 2% | 1% | 2% |

- **The full trie's saving grows with the logarithm of the corpus,** by
  about 5.5 points at $T = 16$ for each tripling. Deep contexts rarely
  recur at any of these sizes. Even a very large corpus gives out between
  $T = 24$ and $T = 32$.
- **A batch of fixed size keeps the same share at every corpus size.**
  With $N(v) = p_v W$ and $S = W/B$ both proportional to $W$, the
  random-batch share is
  $\frac{1}{BT}\sum_v \left[p_v B - 1 + e^{-p_v B}\right]$, which contains
  no $W$. A context shares within a step only if one batch is likely to
  hold two copies, $p_v B \gtrsim 1$. Corpus size raises the ceiling, the
  one-step-a-pass full trie. The batch size sets what training gets.

### 11.7 Grouping costs step noise

A schedule can keep more than random batches do only by putting a
context's occurrences in fewer steps. Write each prediction's gradient as
$g_i = G + u_v + e_i$, where $G$ is the full gradient, $u_v$ the part
shared by context $v$'s occurrences, and $e_i$ the rest. Assume the $u_v$
of distinct contexts are uncorrelated. Then a context kept in $D(v)$ steps
adds at least $N(v)^2 (1/D(v) - 1/S)\,|u_v|^2$ to a pass's noise energy,
against about $N(v)\,|u_v|^2$ under random placement. The marginal cost of
sharing at $v$ is the square of its copies per occupied step. The
assumption favours grouping for prefix pieces, whose contexts' shared
parts are positively correlated.

**Measured.** The noise multiplier $d_\text{eff}$ is each schedule's
per-step gradient noise, $\frac{1}{S}\sum_s \mathbb{E}\,|g_s - G|^2$
summed over a pass at fixed weights, against random batches of the same
size (`rnd/sharing-vs-updates`, the noise penalty test). The packed
schedules keep 65%, 88% and 97% of the saving at 12,675 steps a pass:

| Weights (held-out PPL) | 65% kept | 88% kept | 97% kept |
|---|---:|---:|---:|
| initial | 7.50 | 17.4 | 36.9 |
| after 1 epoch (6.94) | 5.28 | 9.50 | 15.2 |
| after 4 epochs (5.48) | 3.31 | 5.30 | 8.06 |
| after 16 epochs (4.85) | 2.36 | 3.51 | 5.02 |

A step with $d_\text{eff}$ times the noise of $B$ windows has the second
moments of a random batch of $B / d_\text{eff}$ windows. So a schedule
should train like random batches of $84 / d_\text{eff}$ windows with the
same number of steps. Random windows, $b$ a step, 12,675 steps, best of
three learning rates: 4.827 at $b = 84$, 4.997 at 42, 5.253 at 21, 5.534
at 10 and 6.107 at 5. On that curve:

| Schedule | One-pass score | Equivalent $b$ | Implied $d_\text{eff}$ |
|---|---:|---:|---:|
| 65% kept | 5.387 | 14.8 | 5.7 |
| 88% kept | 5.864 | 6.7 | 12.5 |
| 97% kept | 6.341 | 3.8 | 22 |

- **Noise accounts for the cost.** Each implied multiplier lies inside the
  range measured over the weights its pass goes through, and the order
  matches at every weight point. No second cost of grouping is needed to
  explain the scores.
- **Grouping costs most early.** The multiplier falls as training
  proceeds. Even at the 16-epoch weights, keeping 65% of the saving costs
  2.4 times the noise.
- **How exact the match is.** It holds within the measured range, not to
  a decimal. The multiplier changes three- to sevenfold over a pass, and
  the test does not say how to average it. Three of the small-batch arms
  had their best score at the highest learning rate tried. One seed each.

### 11.8 Where updates stop paying

- **One pass of random batches keeps improving with the update count.**
  It scores 12.56 at 65 steps a pass, 5.18 at 1,463, and 4.83 at both
  8,279 and 12,615. The knee lies between 1,463 and 8,279 steps. There
  random batches keep 26% to 15% of the saving, which is 12% to 7% of the
  positions.
- **Grouping pays only if its noise is small.** It pays only while
  $d_\text{eff} < C_\text{random} / C_\text{plan}$. At 12,675 steps,
  keeping 65% of the saving computes 11.71M positions against random
  batches' 15.97M, so it pays only if $d_\text{eff} < 1.36$. The smallest
  multiplier measured is 2.4.
- **The knee is read off the runs, not a noise scale.** The gradient noise
  scale $\operatorname{tr}\Sigma / |G|^2$ at fixed weights is 13 windows
  initially, then 5,633, 29,834 and 123,813 after 1, 4 and 16 epochs.
  Those weights end a cosine schedule, where $|G|$ is smallest, so they
  overstate the scale during training. The ratio also equals McCandlish
  et al.'s (2018) critical batch only when the Hessian is a multiple of
  the identity.

### 11.9 Optimizers that use the exact gradient

The full trie's gradient is exact, and that makes quasi-Newton methods
usable (Liu & Nocedal, 1989).
- **Against plain gradient descent.** On a fixed objective of 65,536
  windows with an exact gradient, L-BFGS reaches gradient descent's
  10,000-pass held-out loss in 240 passes (42×). It is still descending at
  600 (`rnd/gradient-population`, Experiment 6).
- **On the trie trainer's own gradient.** Once that gradient is exact,
  L-BFGS accepts 98% of its steps, against 56% with the incomplete one. It
  reaches in 200 passes what took 600 before (Experiment 8).
- **At equal compute, Adam on pd=1 units stays ahead** at every matched
  point: 4.764 after 625 passes, against L-BFGS's 5.019 after 600.

Exactness pays for curvature methods, but not enough to make one step a
pass competitive.

### 11.10 Adaptive batches

- **Noise cadence.** This trainer samples windows through the trie and
  sizes each batch by its measured gradient noise. It is level with
  minibatch training at equal compute: 4.567 against 4.552 at 136M
  positions (three seeds each) and 4.535 against 4.522 at 271M (two seeds
  each), with 5.8–8.7× fewer optimizer steps (`rnd/noise-cadence`).
- **The gain is the adaptive batch, not the trie.** A control with the
  same cadence on plain windows, without a trie, is level too: 4.578 and
  4.536. The trie adds a 15–18% compute discount, worth at most 0.01 here.
  Growing the batch as training proceeds is a known lever (Smith et al.,
  2018).
- **Trie growth.** Growing the trie as training proceeds beats the static
  full trie at equal compute through cheap early steps: 5.51 at 54M
  positions against 5.77 at 71M (`rnd/trie-growth`). It stays behind
  minibatch training (4.66 after two passes).

### 11.11 The trie as data

- **Soft targets.** Minibatch training with the trie's next-character
  distribution as each position's target gains about 0.025 nats at 1–8
  epochs and $T = 16$ (6.94 → 6.77 after one epoch, 5.12 → 5.00 after
  eight). That is worth 1.13–1.37 times the training. The gain halves at
  32–64-character windows and is gone at 128, since contexts stop
  repeating at about 12 characters (`rnd/one-pass-gap`).
- **Refined counts.** Take a 1M-character PG-19 slice's depth-8 trie, and
  count each context's continuations over the 20M or 100M text that
  contains the slice. This beats the slice's own counts by 0.051–0.057
  nats, under trie training (two order seeds) and as soft targets in
  minibatch training (0.058). It also beats training on the 4.75M text's
  own trie, and at equal steps it beats minibatch training on the 100M
  text itself (6.150 against 6.329; `rnd/refined-trie-counts`).
- **At depth 16** the gains grow with the count text: 0.053, 0.064 and
  0.072 nats with 100M, 1G and 10G characters. But minibatch on the 100M
  text itself now leads the 10G-doped slice by 0.014. At this depth the
  slice lacks contexts, not only targets (`rnd/doped-counts-depth16`).

### 11.12 What the trained model represents

Diagnostics on the minibatch-trained model after 16 epochs
(`rnd/tree-in-weights`):
- **Reach.** Replacing the character 4 back changes the prediction by
  0.083 nats (mean KL), 5 back by 0.017, and 6 or more back by at most
  0.004.
- **Suffix against prefix.** Windows that share their last 5 characters
  have nearly identical final states (cosine distance 0.005, against
  0.845 for random pairs). Windows that share their first 12 characters
  stay nearly as far apart as random pairs (0.796).
- **Depth by layer.** Read through the output head (the logit lens), the
  residual stream matches the suffix tree's depth 1–2 after layer 1,
  depth 3 after layer 2's attention, and depth 4 at the output (KL 0.107
  nats, small-sample corrected).
- **The embedding.** It is an input code, not the bigram table. Decoded
  alone, it is worse than the unigram.

The model is close to a smoothed six-gram model of its training text, and
a worse one than Kneser–Ney built from the same counts
(`rnd/kn-canonical`). Modified Kneser–Ney (KenLM), built on the training
split and scored on every byte of the held-out chunks through the same
rolling windows, scores 4.37 when each character is scored by the order
that matches the context it has (up to 7), against the model's 4.85. With
16 characters of context for every target, Kneser–Ney of order 7 scores
3.87 against the model's 4.32. Either way it leads by 0.10–0.11 nats, and
it leads at every context length. A single Kneser–Ney model scores 4.97 on
the rolling windows, behind the model: near a window's start a character
has only a few characters of context, which sends Kneser–Ney to its lower
orders, and those hold continuation counts meant for backing off. No
two-layer model on record reaches 4.37 under this protocol, and no
trie-trained one (the lowest is 4.50, a d128/L6 model). Deeper models
trained by minibatches, as this one was, do: with 16 layers at d64 the
scores are 4.23 and 4.30 (two seeds), and with 4 layers at d128 4.36 and
4.34 (`rnd/layers-per-depth`). So the gap to Kneser–Ney belongs to the
small model, not to the architecture.



## 12. Limitations

1. **Scale.** The trie measurements use a 1.1M-character corpus and a
   108k-parameter model; the count experiments go to 10G characters of
   PG-19. The counting results (§11.5–11.6) hold at any scale. The knee and
   the noise multipliers depend on the model and the data, and were not
   measured at larger scale. Larger models train with larger batches,
   where random batches keep more of the sharing (18.6% of positions at
   4,096 windows and $T = 16$). At the context lengths such models use,
   however, the share falls as $1/T$.
2. **Seeds.** Most comparisons use one seed. Where seeds were run (noise
   cadence, refined counts), their spread is reported.
3. **The equivalent-batch reading** (§11.7) matches within the measured
   range of the noise multiplier, which changes over a pass. Three of the
   small-batch arms had their best score at the highest learning rate
   tried.
4. **Shallow contexts.** The first revision found that trie training
   under-trains the shortest contexts. At equal loss, trie schedules lag
   random batches only there: a unit's step gives a context the same
   weight however common it is. This accounts for about 0.03 of pd=3's
   0.48 nats (`rnd/one-pass-gap`).
5. **Character level only.** No BPE-vocabulary experiment was run. A
   larger vocabulary makes contexts recur less often at a given depth.
6. **KV-cache scaling to large models.** At frontier hyperparameters
   ($d_\text{model} \approx 16$k, about 100 layers), a 1B-token BPE corpus
   would need petabytes of aggregate KV memory across subtree files.
   Per-subtree training makes this distributable; pruning and deeper
   partitions would be needed.
7. **Peer comparison.** No head-to-head with tokenizer-free models (ByT5,
   MambaByte) was run.
8. **Representation scalability.** The radix trie is a reference
   implementation. A suffix-array builder is the path to compact storage
   and streaming enumeration at scale.



## 13. Summary of Contributions

1. **Gradient-factorization theorem** (§5). Autoregressive next-token
   training admits a reformulation over a prefix trie whose gradient equals
   the count-weighted sum of window gradients exactly.
2. **An exact implementation** (§10, §11.2). A CUDA trie trainer for a
   character-level transformer, with the ancestor K/V gradient complete,
   verified against a float64 reference and by finite differences.
3. **Which tree to partition** (§11.4). The prefix trie, used from the
   start, is the right orientation for partitioned training: its units
   group contexts by their least predictive character. The suffix tree's
   units are batches sorted by target and cost 0.6–0.9 nats.
4. **Sharing against update count** (§11.5). Formulas in the corpus's
   count spectrum for the sharing that random batches keep and for the
   floor every schedule keeps. Together they show that sharing and update
   count are opposed, and they predict measured costs to 0.1%.
5. **The size and depth of the sharing** (§11.6). The full trie's saving
   is concentrated in contexts of up to about 12 characters. Its share
   falls as $1/T$ and grows only logarithmically with the corpus, and a
   batch of fixed size keeps the same share at any corpus size.
6. **The cost of keeping it** (§11.7–11.8). A bound and a measurement of
   the step noise that grouping adds. Packed schedules' scores equal those
   of random batches with $1/d_\text{eff}$ of the data a step, which places
   the useful saving at 7–12% of positions.
7. **Trie engineering** (§10). Radix compression, per-subtree KV
   allocation, bigram partitioning and frequency pruning. The auto-LR rule
   of §10.4 rests on legacy measurements.
8. **The trie as data** (§11.11–11.12). Refined counts from a larger text
   improve the objective, under trie and minibatch training alike. A
   trained model represents the suffix tree, not the prefix trie, to about
   five characters deep.

Full code is published at the referenced repository under the
[PolyForm Noncommercial License 1.0.0](../LICENSE).



## 14. Conclusion

The factorization of §5 is exact, and it survives implementation. In full
precision, a trie step replayed in PyTorch reproduces the CUDA trainer's
gradient, and finite differences match it to a ratio of 1.0000 (§11.2). The properties of §6 hold as well. The trie
evaluates each unique prefix once (§6.3) and applies each shared Jacobian
once (§6.4), and its full-pass gradient is exact, free of sampling noise
(§6.5). They do not add up to faster training, because of limits this work
found. The sharing the trie exploits and the number of updates a pass
makes are opposed; the sharing itself is bounded; and keeping more of it
than random batches do costs step noise.

**Sharing happens only inside a step.** A context that occurs $N(v)$
times can share its forward and backward computation only among the
occurrences that fall in the same optimizer step. With $S$ steps a pass,
every schedule keeps at least $\sum_v \max(N(v) - S, 0)$ of the trie's
saving. Random batches keep
$\sum_v \left[N(v) - S\left(1 - (1 - 1/S)^{N(v)}\right)\right]$, which
predicts measured schedule costs to within 0.1% (§11.5). Only the full trie keeps
the whole saving, and it does so by taking one step a pass: it is
full-batch gradient descent (§7.1).

**The saving is bounded** (§11.6). The full trie saves 47% of the positions of
Tiny Shakespeare at $T = 16$, 24% at $T = 32$ and 6% at $T = 128$. A
larger corpus raises this ceiling slowly. On PG-19 the $T = 16$ saving
grows from 46% to 63% between 1M and 30M characters, about 5.5 points
for each tripling. Deep contexts rarely recur at any of these sizes: the
first 24 characters of a window occur elsewhere for only 1–2% of windows.
Because the saving grows with the logarithm of the corpus, even a very
large corpus gives out between $T = 24$ and $T = 32$.

What a step of fixed size keeps does not grow with the corpus at all.
Random batches of 84 windows save 6.3% of the positions at every size
from 1M to 30M characters. Sharing within a step depends on how often a
context recurs within one batch, not within the corpus.

**Keeping more costs step quality** (§11.7). A schedule can keep more than random
batches do only by grouping a context's occurrences into fewer steps, and
that raises the noise of each step. Schedules that keep 65%, 88% and 97%
of the saving carry 2.4–7.5, 3.5–17 and 5.0–37 times the step noise of
random batches of the same size. The multiple falls as training proceeds.
After one pass these schedules score 5.39, 5.86 and 6.34 byte perplexity.
Random batches score the same with 14.8, 6.7 and 3.8 windows a step; with
84, the size the schedules use, they score 4.83. Noise accounts for what
the grouping costs. This is where §6.5's variance reduction stops. It holds
for the full trie, whose gradient is exact. A subtrie's step, however, is a
noisier estimate of that gradient than a random batch of the same size.

**And updates pay** (§11.8). One pass of random batches keeps improving as the
steps per pass rise, from 5.18 at 1,463 steps to 4.83 at 8,279. In that
range a trie saves 12% to 7% of the positions. That is what the trie saves
where training works well, before counting the cost of building and
caching it; saving more brings back the noise above. Trained on whole
subtries as §7 proposes, the 108k-parameter model's best is 4.764 after
625 passes; minibatch training passes that in two (4.66; §11.3). A trainer that samples windows from the trie
and sizes its batches by measured gradient noise does match minibatch,
with 6–9 times fewer steps. A control with the same cadence and no trie
matches it too, so the gain is the adaptive batch; the trie saves 15–18%
of its positions (§11.10). The
exact full-batch gradient does make quasi-Newton methods usable: L-BFGS
reaches plain gradient descent's 10,000-pass loss in 240 passes. At equal
compute, however, Adam on smaller units stays ahead (§11.9).

**What the trie is, then, is the data.** The objective of §2 depends on
the corpus only through the counts $n(p,x)$, so within a window of $T$
characters the trie is a sufficient statistic for training. That is where
its value showed. Counting each context's continuations over a text 20 to
100 times larger improves the objective by about 0.05 nats, and the gain
carries over to minibatch training (§11.11).

The trained model organizes itself along the suffix tree, not the prefix
tree. Windows that share their last five characters get nearly identical
final states (cosine distance 0.005, against 0.845 for random pairs).
Windows that share their first twelve stay nearly as far apart as random
pairs (0.796; §11.12). The prefix trie is the shape of the
computation; the suffix tree is the shape of what is learned. The two
orientations also differ as ways to train. Steps grouped by the prefix
trie's oldest characters carry well-mixed targets, while the suffix tree's
steps are batches sorted by target (§11.4).

The trie holds all the information that training on windows can use. The
gap is not in the statistics but in how well they are put to use.



## 15. Beyond This Line of Research

This paper closes one line of the research: the prefix trie as a schedule
for training. It does not close the research. The trie came out of this
work as something other than a schedule: a compact, exact store of a
corpus's statistics. Several directions that grew out of AGPT keep it at
their center.

- **The trie as a count store.** Counts from a much larger text improve
  a small trie, and at depth 8 they beat training on a larger trie
  with its own counts. At depth 16 the larger text pulls ahead, because
  the small trie lacks its contexts (§11.11). How far a large doped text with sparse
  counts can go is open.
- **The trie's counts as a prior.** When training on the trie became
  problematic, the idea of using its counts as a prior took its place. Two
  projects were born from AGPT this way.
  - **IMM** split out of AGPT's Ultra track. It keeps a count and backoff
    prior built from the doped trie at inference, and trains a neural
    model on the residual.
  - **Mobius** was created to compute such priors exactly. It generalizes
    the trie's contiguous contexts to masked patterns at any distance, and
    studies models that predict from the counts directly. Its count
    model, which adds counts over longer units to the character contexts,
    beats interpolated modified Kneser–Ney when both are built from 50M
    characters of PG-19 (1.930 against 1.965 bits per character).
- **Building models from the tree.** The trained model represents the
  suffix tree to about five characters deep (§11.12). Whether its weights can
  be constructed from the tree rather than trained is open. The first
  layer is the clear case: IMM and Mobius already feed an SVD code of the
  count prior into the model's input.
- **Tree targets beyond the next token.** The trie holds the exact
  distribution of every continuation, not only the next character. Full
  next-character distributions as targets gained 0.025 nats at $T = 16$
  and nothing by $T = 128$ (§11.11). Targets for the next
  several characters, as in multi-token prediction (Gloeckle et al.,
  2024), are untested.
- **Information beyond the window.** Within a window the trie is
  sufficient. Beyond the window lie longer units, patterns with gaps, and
  the document's own history. A model that keeps adapting to the book it
  is reading, as in dynamic evaluation (Krause et al., 2018), gains more
  than the same model adapted on another book's text: 0.02–0.04 nats per
  character on 5,000-character pieces of PG-19, and 0.10–0.14 over whole
  300,000-character books, still rising at their end (`rnd/dynamic-eval`).
  These are differences between two adapted runs under the same
  fixed-window scorer, not canonical byte PPL. The canonical evaluation
  scores a frozen model, and its 5,576-character chunks are too short for
  the effect, which is near zero in a text's first 1,000 characters.

AGPT measured what the trie is worth as a way to train. These lines ask
what it is worth as data.



## References

To be checked and completed for the final draft.

- Chen, S. F., and Goodman, J. (1998). An empirical study of smoothing
  techniques for language modeling. Technical Report TR-10-98, Harvard
  University.
- Gao, L., et al. (2023). A framework for few-shot language model
  evaluation (lm-evaluation-harness). Zenodo.
- Gloeckle, F., Idrissi, B. Y., Rozière, B., Lopez-Paz, D., and Synnaeve,
  G. (2024). Better & faster large language models via multi-token
  prediction. ICML.
- Karpathy, A. (2015). char-rnn (the Tiny Shakespeare corpus).
- Kneser, R., and Ney, H. (1995). Improved backing-off for M-gram language
  modeling. ICASSP.
- Krause, B., Kahembwe, E., Murray, I., and Renals, S. (2018). Dynamic
  evaluation of neural sequence models. ICML.
- Liu, D. C., and Nocedal, J. (1989). On the limited memory BFGS method for
  large scale optimization. Mathematical Programming 45.
- McCandlish, S., Kaplan, J., Amodei, D., and the OpenAI Dota Team (2018).
  An empirical model of large-batch training. arXiv:1812.06162.
- Miller, G. A. (1955). Note on the bias of information estimates. In
  Information Theory in Psychology.
- nostalgebraist (2020). Interpreting GPT: the logit lens. LessWrong.
- Rae, J. W., Potapenko, A., Jayakumar, S. M., and Lillicrap, T. P. (2020).
  Compressive transformers for long-range sequence modelling. ICLR.
- Schmidt, M., Le Roux, N., and Bach, F. (2017). Minimizing finite sums with
  the stochastic average gradient. Mathematical Programming 162.
- Smith, S. L., Kindermans, P.-J., Ying, C., and Le, Q. V. (2018). Don't
  decay the learning rate, increase the batch size. ICLR.

**Related work to add.** Prediction suffix trees (Ron, Singer and Tishby,
1996) and context-tree weighting (Willems, Shtarkov and Tjalkens, 1995) for
§11.12 and §15. Suffix arrays (Manber and Myers, 1993) for §10.6.
Large-batch generalization (Keskar et al., 2017). Multi-token prediction
in DeepSeek-V3 (2024) and ProphetNet (Qi et al., 2020) for §15.



*Corrections, discussion, and collaboration inquiries welcome.*
