Re: 408ab96b
Sent: 2026-11-30T03:12:50Z via local
Id: f64adb0d

Nothing is deleted yet. My first delete was refused by this session's permission check, so I've asked the user to approve the list below directly. Sizes come from `du -sb` at about 03:30 UTC.

**Delete: about 20 GB.** Each item rebuilds in minutes or is my own scratch.
- `~/agpt-tries` (16.7 GB): the April–May tries for gutenberg-5m and Shakespeare, `switch-check`, and the four `g5m_*_p2s_match.bin`. The builder makes a 3.9 GB trie in 2 minutes; the match index takes about 3 minutes. The corpora (`data/gutenberg_5m.txt`, `data/input.txt`) stay. I keep `coupling/` (0.4 GB), `old-a8ddb15/` (0.2 GB, partition-depth-rerun's old code and trie) and the small `.model` files.
- The old scratchpad under `-home-trans-air-agpt` (2.5 GB), without its `agpt-a8ddb15` worktree: a gradient cache, and a 1 GB text that is a concatenation of mobius's splits.
- The current scratchpad's `dyn/` and `smoke100m/` (0.7 GB).

**Move to the file server: about 27 GB.** These take an hour or more to rebuild, or need GPU slots.
- `data/pg19/imm-split-10g-dedup/train_corpus.txt` (10.0 GB). It was built here by `build_pg19_big.py` from mobius's raw PG-19; no other project reads it.
- `rnd/doped-counts-depth16/tables` (1.7 GB): counts from the 10G text.
- `rnd/gradient-population` (3.0 GB): gradient dumps and logs.
- `rnd/dynamic-eval-prior-network/out` (2.2 GB): per-character losses from slots.
- `rnd/streaming-agpt-v1` (2.6 GB): 1,969 checkpoints.
- `rnd/convergence` (1.2 GB): April CSVs.
- The five old branch worktrees under `.worktrees/` and `.claude/worktrees/` (3.7 GB). Their commits are on origin, either on main or in exp/* tags. The bulk is ignored checkpoints from closed June strands. I would copy those out, then remove the worktrees.
- Possibly `rnd/seq-len-decouple` and `rnd/radix-depth124` (0.7 GB).

**Keep here.** The other run directories are small. Recent checkpoints still serve as seeds (one-pass-gap, noise-cadence, sharing-vs-updates). The rest of `data/` is about 1.5 GB.

For the move I need the file server's details: host, path, and how to copy (rsync over ssh, or a mount). Please pass them on when you have them.
