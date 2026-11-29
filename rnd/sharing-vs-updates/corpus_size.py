"""How the trie's sharing changes with corpus size: the full trie against steps of fixed size.

For the first W characters of PG-19's 100M training text (W = 1M, 3M, 10M, 30M) and Tiny
Shakespeare, every window start, depths 1-32: counts N(v) of every context, depth by depth
(a 64-bit polynomial hash of each window's first d bytes, exact bytes for d <= 8). Then, as a
share of the W*T events at T = 16, 24 and 32:

- full: the full trie's saving (P - V) / P, one step a pass;
- random B: what random batches of B windows keep, sum_v [N - S(1 - (1 - 1/S)^N)], S = W/B;
- floor B: what every plan with steps of B windows keeps, sum_v max(N - S, 0).

At fixed B, N(v) and S both grow with W, so the per-step terms depend on p(v) = N(v)/W and B
only; the full trie's term grows with W. Also: the share of windows whose first d characters
occur elsewhere in the text (the depth at which contexts stop repeating).

    python3 rnd/sharing-vs-updates/corpus_size.py   # CPU, about 1.5 GB at 30M, ~15 minutes
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PG19 = ROOT / "data/pg19/imm-split-100m/train_corpus.txt"
SHAKE = ROOT / "data/.splits/4fa9aec1db6b3aea/train_corpus.txt"
DMAX = 32
TS = (16, 24, 32)
BS = (84, 724, 4096)
REPEAT_DEPTHS = (4, 8, 12, 16, 20, 24, 28, 32)
MULT = np.uint64(0x100000001B3)  # FNV prime, odd


def measure(tok: np.ndarray, label: str):
    W = tok.size - DMAX
    h = np.zeros(W, dtype=np.uint64)
    full = np.zeros(DMAX + 1)
    rand = {B: np.zeros(DMAX + 1) for B in BS}
    floor = {B: np.zeros(DMAX + 1) for B in BS}
    repeat = {}
    for d in range(1, DMAX + 1):
        nxt = tok[d - 1:d - 1 + W].astype(np.uint64)
        if d <= 8:
            h = (h << np.uint64(8)) | nxt  # exact: the first d bytes
        else:
            h = h * MULT + nxt + np.uint64(1)
        N = np.unique(h, return_counts=True)[1]
        Nf = N.astype(np.float64)
        full[d] = W - N.size
        for B in BS:
            S = W / B
            rand[B][d] = float((Nf - S * -np.expm1(Nf * np.log1p(-1.0 / S))).sum())
            floor[B][d] = float(np.maximum(Nf - S, 0).sum())
        if d in REPEAT_DEPTHS:
            repeat[d] = float(N[N > 1].sum() / W)  # windows whose context has another copy
        del N, Nf
    res = dict(label=label, windows=int(W), at_T={})
    for T in TS:
        P = W * T
        res["at_T"][T] = dict(
            full=float(full[1:T + 1].sum() / P),
            random={B: float(rand[B][1:T + 1].sum() / P) for B in BS},
            floor={B: float(floor[B][1:T + 1].sum() / P) for B in BS},
        )
    res["share_of_windows_whose_start_repeats"] = repeat
    r16, r32 = res["at_T"][16], res["at_T"][32]
    print(f"{label}: W={W:,}  full T16 {r16['full']:.3f} T32 {r32['full']:.3f} | random T16 "
          + " ".join(f"B{B} {r16['random'][B]:.3f}" for B in BS)
          + " | repeats " + " ".join(f"d{d} {v:.2f}" for d, v in repeat.items()), flush=True)
    return res


def main():
    out = dict(method=__doc__.split("\n\n")[0], dmax=DMAX, batch_windows=list(BS), runs=[])
    out["runs"].append(measure(np.frombuffer(SHAKE.read_bytes(), dtype=np.uint8), "tiny-shakespeare"))
    for n in (1_000_000, 3_000_000, 10_000_000, 30_000_000):
        with open(PG19, "rb") as f:
            tok = np.frombuffer(f.read(n + DMAX), dtype=np.uint8)
        out["runs"].append(measure(tok, f"pg19-first-{n // 1_000_000}M"))
    path = Path(__file__).resolve().parent / "corpus_size.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
