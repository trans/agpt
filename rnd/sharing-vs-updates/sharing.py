#!/usr/bin/env python3
"""Sharing against update count, from the trie's counts alone (rnd/sharing-vs-updates).

The trie of Tiny Shakespeare's training windows (every start, T=16, the one-pass-gap corpus):
the count N(v) of every context v. For S equal steps a pass it gives
  - the positions a trie trainer computes under random batches, sum_v S(1 - (1 - 1/S)^N(v)),
    checked against the plan costs one-pass-gap measured by simulating the plans;
  - the floor any plan keeps, sum_v max(N(v) - S, 0), and its slope, the number of contexts
    seen more than S times;
  - how much of the trie's saving lives in contexts seen at most S times, and the factor
    sum N^2 / sum N by which keeping each of them in one step multiplies their part of the step
    noise (the bound in the README, equal weights).
Also the noise scale B_noise ~ n (noise/signal)^2 from agpt's noise-cadence log, if present.
Writes sharing.json. CPU, ~0.4 GB.

    CUDA_VISIBLE_DEVICES= python3 -I sharing.py
"""
import json
import math
import re
import statistics
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "src/tools"))
from trie_plan import prefix_keys  # noqa: E402

T = 16
CORPUS = ROOT / "data/.splits/4fa9aec1db6b3aea/train_corpus.txt"
EVENTS = 16953872  # one-pass-gap: every pass has this many events
MEASURED = {65: 12.72e6, 1463: 14.89e6, 12675: 15.98e6}  # one-pass-gap follow-up 6, random equal batches
CADENCE_LOG = ROOT / "rnd/noise-cadence/20261122T055054-f0-t4-b136-lr0-006/train.log"


def main():
    tok = np.frombuffer(CORPUS.read_bytes(), dtype=np.uint8)
    W = EVENTS // T
    keys = prefix_keys(tok, W, T)
    counts, sizes = [], []
    for d in range(T):
        _, c = np.unique(keys[d], return_counts=True)
        counts.append(c)
        sizes.append(c.size)
    del keys
    N = np.concatenate(counts).astype(np.float64)
    depth = np.repeat(np.arange(1, T + 1), sizes)
    P, V = N.sum(), N.size
    save = P - V
    res = {"windows": W, "events": int(P), "contexts": int(V), "trie_saving": int(save), "plans": []}
    print(f"{W:,} windows, {int(P):,} events, {int(V):,} distinct contexts; the full trie saves {int(save):,}")

    def rand_D(S):
        return S * -np.expm1(N * np.log1p(-1.0 / S)) if S > 1 else np.ones_like(N)

    for S in [1, 65, 518, 1463, 8279, 12675, 65000, W]:
        Dr = rand_D(S)
        c_rand = float(Dr.sum())
        floor = float(np.maximum(N - S, 0).sum())
        over = int((N > S).sum())
        slope = (P - rand_D(S * 1.01).sum() - (P - c_rand)) / (0.01 * S)
        small = N <= S
        row = {"steps": S, "batch_windows": round(W / S, 1),
               "random_positions_M": round(c_rand / 1e6, 3),
               "measured_positions_M": MEASURED.get(S, 0) / 1e6 or None,
               "random_kept": round((P - c_rand) / save, 4), "floor_kept": round(floor / save, 4),
               "contexts_seen_more_than_S": over, "random_slope_per_step": round(float(slope), 1),
               "saving_in_contexts_seen_at_most_S": round(float((N[small] - 1).sum() / save), 4),
               "noise_factor_keeping_them_whole": round(float((N[small] ** 2).sum() / N[small].sum()), 1)
               if small.any() else None}
        res["plans"].append(row)
        print(f"S={S:>9,} ({W / S:>9.1f} windows a step): random {c_rand / 1e6:7.3f}M positions"
              f"{'' if S not in MEASURED else f' (measured {MEASURED[S] / 1e6:.2f}M)'}, kept {row['random_kept']:.1%}; "
              f"floor {row['floor_kept']:.1%}; {over:,} contexts seen > S times, random slope {slope:,.1f}; "
              f"N<=S hold {row['saving_in_contexts_seen_at_most_S']:.1%} of the saving, "
              f"factor {row['noise_factor_keeping_them_whole']}")
    res["saving_by_depth"] = {int(k): round(float((N[depth == k] - 1).sum() / save), 4) for k in range(1, T + 1)}

    if CADENCE_LOG.exists():
        rows = []
        for line in CADENCE_LOG.open():
            m = re.search(r"noise-step (\d+): windows=(\d+).*?noise/signal=([0-9.]+)", line)
            if m:
                rows.append((int(m[1]), int(m[2]), float(m[3])))
        tenths = []
        for k in range(10):
            r = rows[k * len(rows) // 10:(k + 1) * len(rows) // 10]
            tenths.append({"steps": [r[0][0], r[-1][0]], "windows": [min(x[1] for x in r), max(x[1] for x in r)],
                           "median_ratio": round(statistics.median(x[2] for x in r), 3),
                           "median_B_noise_windows": round(statistics.median(x[1] * x[2] ** 2 for x in r))})
        res["cadence_noise_scale"] = {"log": str(CADENCE_LOG.relative_to(ROOT)), "steps": len(rows), "tenths": tenths}
        print("noise scale n*(noise/signal)^2 by tenth:", [t["median_B_noise_windows"] for t in tenths])
    (HERE / "sharing.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
