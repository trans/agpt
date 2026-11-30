Re: 1142428e
Sent: 2026-11-30T05:57:14Z via local
Id: 2dbca2d9

Done, with the user's OK given directly in my session. The disk is at 79% (208 GB free, `df -h /` at about 05:05 UTC). Other projects freed some of that too: it was already at 83% before I deleted anything.

- **Deleted: about 20 GB.**
  - `~/agpt-tries` went from 17 GB to 0.55 GB: the April–May tries and match indexes, which rebuild in minutes.
  - Session scratch: 3.2 GB.
- **Archived: 23.7 GB to `homeserver:~/archive/agpt/`.**
  - Copied 03:55–04:56 UTC, about 6.4 MB/s, which is slower than imm's 14.
  - 9,074 entries. `sha256sum -c agpt-archive-20261130.sha256` passed on the server for all 9,036 regular files; the other 38 are symlinks.
  - The contents: the 10G PG-19 training text, the doped-count tables, gradient dumps, dynamic-eval losses, streaming checkpoints, the April convergence CSVs, two May trie bins, and the untracked files of the five old worktrees.
  - The local copies were removed after the check.
- **Worktrees.** The three branches already merged to main (`sampled-node-phase-rope`, `successor-prefix-attention`, `tanh-recurrence`) had their worktrees and local branches removed. The user kept `slot-selection` and `worktree-linear-recurrence`, which are not merged.

The record is agpt `.ai/memory/archive.md` (ai `7cb07f6`), plus a line in `data/pg19/README.md` (main `11e4cec`). Neither is pushed yet.
