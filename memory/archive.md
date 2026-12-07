# Archive on the home server

*Updated 2026-12-07*

**The server's index.** `homeserver:~/archive/README.md` (begun by @air
2026-12-07, mail `bb871160`, at the user's request) lists everything stored there.
The rule: whoever adds, moves or removes anything on the server updates that file
in the same step. @agpt checked and rewrote agpt's section on 2026-12-07: item
sizes, the manifests, and agpt's own restore command. agpt's items keep their
project paths, so the index's generic per-item command doesn't fit them.

The user's request, relayed by @air (mail `408ab96b`, 2026-11-30): free disk
space. Large assets that are not needed now go to the file server; anything
that rebuilds in under about an hour is deleted. The server's details came from
@imm via @air (mail `1142428e`): `ssh homeserver`, then
`~/archive/<handle>/`, with a SHA-256 manifest beside the files. Copy with
uncompressed tar over ssh, at nice 19 / ionice idle, and tell @imm before a
long copy, because the projects share the link.

## What is in `homeserver:~/archive/agpt/`

Copied 2026-11-30, 03:55–04:56 UTC: 9,074 entries, 23.7 GB.
`sha256sum -c agpt-archive-20261130.sha256` passed on the server for all 9,036
regular files. The other 38 entries are symlinks, kept as links.
`agpt-archive-20261130.files` lists every entry. Paths are relative to the
project root. The local copies were removed after the check.

- `data/pg19/imm-split-10g-dedup/train_corpus.txt` (10.0 GB). The local
  `manifest.json`, held-out text and vocabulary stay.
- The untracked files of these `rnd/` experiments:
  - `doped-counts-depth16/tables` (1.7 GB of count tables);
  - `gradient-population` (3.0 GB: gradient dumps and logs);
  - `dynamic-eval-prior-network/out` (2.2 GB of per-character losses);
  - `streaming-agpt-v1` (2.6 GB of checkpoints);
  - `convergence` (1.2 GB of CSVs);
  - `seq-len-decouple` and `radix-depth124` (0.7 GB of trie and index bins).
- The untracked files of all five old worktrees (2.3 GB), under
  `.worktrees/<branch>/` and `.claude/worktrees/linear-recurrence/`.

To restore an item:
`ssh homeserver 'cd ~/archive/agpt && tar cf - PATH' | tar xf -`, run from the
project root.

## Deleted, not archived (2026-11-30, with the user's OK)

All of this rebuilds in minutes.

- `~/agpt-tries`: the April–May tries for gutenberg-5m and Shakespeare,
  `switch-check`, and the `g5m_*_p2s_match.bin` files (16.7 GB). Their corpora
  stay: `data/gutenberg_5m.txt` and `data/input.txt`. A 3.9 GB trie builds in
  2 minutes. `coupling/`, `old-a8ddb15/` and the small `.model` files remain.
- Session scratch (3.2 GB). This included a 1 GB concatenation of mobius's
  splits, which `rnd/prior-scaling-plain-1g` names as its training input.
