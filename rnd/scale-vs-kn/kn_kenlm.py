"""KenLM modified Kneser-Ney on scale-vs-kn's Gutenberg comparison (2026-12-12).

The 2026-05-23 comparison set AGPT d64/L6 (3.75 +- 0.014) against nltk's
KneserNeyInterpolated at order 6 (3.96). nltk's KN uses one fixed discount (0.1) for every
order, and order 6 was as far as nltk's speed allowed. This scores KenLM's interpolated
modified Kneser-Ney (three discounts per order, estimated from the counts) on the same text:

  - training text: data/gutenberg_5m.txt, one sequence of byte tokens, newlines included;
  - held-out: scripts/build_proper_heldout.py's war_peace tail (200,000 chars), rebuilt into
    KN_WORK (the original /tmp/gut_holdout_proper.txt is gone);
  - "legacy" positions: targets 16..10,015, each with its 16 preceding characters, as
    bin/agpt_sliding_window_perplexity --pool deep_only --d 16 --max-positions 10000 scored
    the AGPT models (KN uses the last order-1 of them);
  - "nltk" positions: targets order-1 .. order-1+9,999 with order-1 characters of context,
    as src/tools/agpt_kn_baseline.py scored nltk's KN;
  - "all": every target from 16 to the end of the held-out, 16 characters of context.

PPL is per character: exp(mean NLL).

Run (CPU, a few minutes):
    KENLM_BIN=<kenlm build>/bin KN_WORK=<scratch dir> CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 \
        nice -n 19 ionice -c 3 python3 rnd/scale-vs-kn/kn_kenlm.py
Writes rnd/scale-vs-kn/kn_kenlm.json.
"""
import hashlib
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "kn_kenlm.json"
KENLM_BIN = Path(os.environ["KENLM_BIN"])
WORK = Path(os.environ["KN_WORK"])
TRAIN = ROOT / "data/gutenberg_5m.txt"
ORDERS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 12]
D = 16
NPOS = 10000


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def tok(b):
    return format(b, "02x")


def query_logs(arpa, seq):
    """log10 probabilities of every token of one sequence (null start context)."""
    text = " ".join(tok(b) for b in seq) + "\n"
    out = subprocess.run([str(KENLM_BIN / "query"), "-n", "-v", "word", str(arpa)],
                         input=text, capture_output=True, text=True, check=True).stdout
    logs = [float(m.group(1)) for m in re.finditer(r"\S+=\d+ \d+ (-?[\d.e+-]+|-inf)", out)]
    assert len(logs) == len(seq), (len(logs), len(seq))
    oov = len(re.findall(r"=0 \d+ ", out))
    return logs, oov


def ppl(logs, idx):
    nll = sum(-logs[i] * math.log(10) for i in idx)
    return math.exp(nll / len(idx)), nll / len(idx)


def main():
    t0 = time.time()
    WORK.mkdir(parents=True, exist_ok=True)
    held_path = WORK / "gut_holdout_proper.txt"
    log = subprocess.run(["python3", "scripts/build_proper_heldout.py", str(held_path), "200000"],
                         cwd=ROOT, capture_output=True, text=True, check=True).stderr
    train = TRAIN.read_bytes()
    held = held_path.read_bytes()
    assert set(held) <= set(train)
    corpus = WORK / "gut_train_tokens.txt"
    corpus.write_text(" ".join(tok(b) for b in train) + "\n")

    out = {
        "train": str(TRAIN.relative_to(ROOT)), "train_sha256": sha256_bytes(train),
        "heldout": "scripts/build_proper_heldout.py <out> 200000 (war_peace tail)",
        "heldout_sha256": sha256_bytes(held), "heldout_chars": len(held),
        "heldout_build_log": log.strip().splitlines(),
        "kenlm": {"source": "tools/kenlm", "commit": subprocess.run(
            ["git", "-C", str(ROOT / "tools/kenlm"), "rev-parse", "HEAD"],
            capture_output=True, text=True).stdout.strip(),
            "build": "cmake Release, KENLM_MAX_ORDER=12", "lmplz": "-o N -S 1G"},
        "recorded_2026_05_23": {"agpt_d64_L6_200SE_3seeds": "3.75 +- 0.014 (legacy positions)",
                                "nltk_kn_order6": 3.96},
        "orders": {},
    }
    legacy = list(range(D, D + NPOS))
    every = list(range(D, len(held)))
    for n in ORDERS:
        arpa = WORK / f"gut_o{n}.arpa"
        cmd = [str(KENLM_BIN / "lmplz"), "-o", str(n), "-S", "1G", "-T", str(WORK) + "/"]
        r = subprocess.run(cmd, stdin=corpus.open(), stdout=arpa.open("w"), stderr=subprocess.PIPE, text=True)
        fallback = False
        if r.returncode != 0:
            cmd.append("--discount_fallback")
            subprocess.run(cmd, stdin=corpus.open(), stdout=arpa.open("w"), stderr=subprocess.PIPE,
                           text=True, check=True)
            fallback = True
        logs, oov = query_logs(arpa, list(held))
        res = {"discount_fallback": fallback, "oov_words": oov}
        res["legacy_ppl"], res["legacy_nats"] = ppl(logs, legacy)
        res["all_ppl"], res["all_nats"] = ppl(logs, every)
        # nltk protocol: targets order-1 .. order-1+NPOS-1, context = the order-1 chars before;
        # a fresh sequence per target so the context is exactly those chars.
        lines = [list(held[i - (n - 1):i + 1]) for i in range(n - 1, n - 1 + NPOS)]
        text = "".join(" ".join(tok(b) for b in s) + "\n" for s in lines)
        q = subprocess.run([str(KENLM_BIN / "query"), "-n", "-v", "word", str(arpa)],
                           input=text, capture_output=True, text=True, check=True).stdout
        per_line = [float(m.group(1)) for m in re.finditer(r"\S+=\d+ \d+ (-?[\d.e+-]+|-inf)", q)]
        assert len(per_line) == n * NPOS
        lastlogs = per_line[n - 1::n]
        nll = sum(-x * math.log(10) for x in lastlogs) / NPOS
        res["nltk_positions_ppl"], res["nltk_positions_nats"] = math.exp(nll), nll
        out["orders"][str(n)] = res
        print(n, round(res["legacy_ppl"], 4), round(res["nltk_positions_ppl"], 4), round(res["all_ppl"], 4),
              "fallback" if fallback else "", flush=True)
        arpa.unlink()
    out["wall_seconds"] = time.time() - t0
    OUT.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
