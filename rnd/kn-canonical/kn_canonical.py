"""Kneser-Ney on the canonical Shakespeare split, scored the way the canonical evaluation
scores the AGPT models.

The older KN figure (rnd/kn-shakespeare-baseline, order 7, 4.114) was built on another
carve of the corpus and scored by KenLM's sentence protocol, which dropped the newlines
(53,681 tokens for 55,760 characters). Here:

  - the model is KenLM's interpolated modified Kneser-Ney (lmplz), built on the canonical
    split's training text (data/.splits/4fa9aec1db6b3aea/train_corpus.txt) as one sequence
    of byte tokens, newlines included;
  - each of the 10 held-out chunks is scored separately and every byte is predicted;
  - "rolling" replicates lm-eval's loglikelihood_rolling for a model with max_length 16 (the
    d64/L2 models' seq_len): lm_eval.utils.get_rolling_token_windows with the newline as
    the prefix token (agpt_hf's BOS/EOS) and context_len 1, made disjoint. A character's
    context is what the model would see in its window. byte PPL = exp(total NLL / total
    bytes), as lm-eval's byte_perplexity;
  - "fixed" replicates agpt_fixed_token_perplexity: targets 16..N-1 of each chunk, each with
    its 16 preceding characters (KN uses the last order-1 of them);
  - "full" scores every byte with all of its chunk's preceding characters (the newline
    prefix at the chunk's start), the plain n-gram reading;
  - "rolling_order_matched" scores the rolling protocol's characters with the model whose
    order matches the context they have (order k+1 for k characters, up to N): in one
    order-N model a truncated context backs off to continuation counts.

Check of the protocol: the same window code runs the 16-epoch d64/L2 model of
rnd/one-pass-gap (the HF checkpoint lm-eval scored) and must reproduce its result.json
rolling byte PPL, 4.8537.

Run (CPU, ~2 min):
    KENLM_BIN=<kenlm build>/bin KN_WORK=<scratch dir> CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 \
        nice -n 19 ionice -c 3 python3 rnd/kn-canonical/kn_canonical.py
Writes rnd/kn-canonical/kn_canonical.json.
"""
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPLIT = ROOT / "data/.splits/4fa9aec1db6b3aea"
OUT = Path(__file__).resolve().parent / "kn_canonical.json"
KENLM_BIN = Path(os.environ["KENLM_BIN"])
WORK = Path(os.environ["KN_WORK"])
ORDERS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 12]
T = 16          # max_length of the d64/L2 HF models (seq_len)
PREFIX = 0x0A   # agpt_hf: BOS/EOS default to the newline
CHECK_RUN = ROOT / "rnd/one-pass-gap/20261115T015547-cv-e16-lr0-006"

from lm_eval.utils import get_rolling_token_windows, make_disjoint_window  # noqa: E402


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def tok(b):
    return format(b, "02x")


def rolling_windows(ids):
    return [make_disjoint_window(w) for w in
            get_rolling_token_windows(token_list=ids, prefix_token=PREFIX, max_seq_len=T, context_len=1)]


def score_lines(arpa, lines):
    """lines: list of (byte list, first index to score). Returns summed NLL (nats) and count."""
    text = "".join(" ".join(tok(b) for b in seq) + "\n" for seq, _ in lines)
    out = subprocess.run([str(KENLM_BIN / "query"), "-n", "-v", "word", str(arpa)],
                         input=text, capture_output=True, text=True, check=True).stdout
    logs = [float(m.group(1)) for m in re.finditer(r"\S+=\d+ \d+ (-?[\d.e+-]+|-inf)", out)]
    oov = len(re.findall(r"=0 \d+ ", out))
    assert len(logs) == sum(len(s) for s, _ in lines), (len(logs), sum(len(s) for s, _ in lines))
    nll, n, k = 0.0, 0, 0
    by_ctx = {}  # characters of context available (capped at T) -> [nll, count]
    for seq, first in lines:
        for j in range(first, len(seq)):
            x = -logs[k + j] * math.log(10)
            nll += x
            n += 1
            e = by_ctx.setdefault(min(j, T), [0.0, 0])
            e[0] += x
            e[1] += 1
        k += len(seq)
    return nll, n, oov, by_ctx


def kn_protocols(arpa, chunks):
    roll, fixed, full = [], [], []
    for ids in chunks:
        for a, b in rolling_windows(ids):
            roll.append((a + b, len(a)))
        fixed.append((ids, T))
        full.append(([PREFIX] + ids, 1))
    res = {}
    for name, lines in (("rolling", roll), ("fixed", fixed), ("full", full)):
        nll, n, oov, by_ctx = score_lines(arpa, lines)
        res[name] = {"byte_ppl": math.exp(nll / n), "nats": nll / n, "scored": n, "oov_words": oov}
        if name == "rolling":
            res[name]["nats_by_context"] = {c: v[0] / v[1] for c, v in sorted(by_ctx.items())}
            res[name]["count_by_context"] = {c: v[1] for c, v in sorted(by_ctx.items())}
    return res


def model_check(chunks):
    """Rolling byte PPL of the 16-epoch d64/L2 model through the same windows."""
    import torch
    sys.path.insert(0, str(ROOT / "src/tools"))
    import agpt_hf  # noqa: F401  (registers the HF classes)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    hf = CHECK_RUN / "hf_checkpoint"
    tk = AutoTokenizer.from_pretrained(hf)
    model = AutoModelForCausalLM.from_pretrained(hf, torch_dtype=torch.float32).eval()
    prefix = tk.bos_token_id
    assert tk.convert_ids_to_tokens(prefix) == "\n"
    nll, nbytes = 0.0, 0
    by_ctx = {}
    with torch.no_grad():
        for ids_bytes in chunks:
            text = bytes(ids_bytes).decode()
            ids = tk(text, add_special_tokens=False)["input_ids"]
            assert len(ids) == len(text)
            for a, b in (make_disjoint_window(w) for w in get_rolling_token_windows(
                    token_list=ids, prefix_token=prefix, max_seq_len=T, context_len=1)):
                inp = torch.tensor([(a + b)[:-1]])
                lp = torch.log_softmax(model(inp).logits[0, -len(b):].float(), dim=-1)
                x = -lp.gather(1, torch.tensor(b).view(-1, 1)).view(-1)
                nll += x.sum().item()
                for i, xi in enumerate(x.tolist()):
                    e = by_ctx.setdefault(min(len(a) + i, T), [0.0, 0])
                    e[0] += xi
                    e[1] += 1
            nbytes += len(text.encode())
    ref = json.loads((CHECK_RUN / "result.json").read_text())["metrics"]["lm_eval_rolling_byte_perplexity"]
    return {"run": str(CHECK_RUN.relative_to(ROOT)), "this_code": math.exp(nll / nbytes),
            "result_json": ref, "fixed_result_json": json.loads((CHECK_RUN / "result.json").read_text())
            ["metrics"]["agpt_fixed_token_perplexity"],
            "rolling_nats_by_context": {c: v[0] / v[1] for c, v in sorted(by_ctx.items())}}


def main():
    t0 = time.time()
    WORK.mkdir(parents=True, exist_ok=True)
    train = (SPLIT / "train_corpus.txt").read_bytes()
    chunk_files = sorted((SPLIT / "heldout_chunks").glob("chunk_*.txt"))
    chunks = [list(p.read_bytes()) for p in chunk_files]
    assert set(b for c in chunks for b in c) <= set(train)
    corpus = WORK / "train_tokens.txt"
    corpus.write_text(" ".join(tok(b) for b in train) + "\n")

    out = {
        "split": str(SPLIT.relative_to(ROOT)),
        "train_sha256": sha256(SPLIT / "train_corpus.txt"),
        "heldout_chunk_sha256": [sha256(p) for p in chunk_files],
        "heldout_bytes": sum(len(c) for c in chunks),
        "kenlm": {"source": "tools/kenlm", "commit": subprocess.run(
            ["git", "-C", str(ROOT / "tools/kenlm"), "rev-parse", "HEAD"],
            capture_output=True, text=True).stdout.strip(),
            "build": "cmake Release, KENLM_MAX_ORDER=12", "lmplz": "-o N -S 1G",
            "note": "lmplz rejects the 1-gram discounts (65 character types); --discount_fallback "
                    "substitutes D1=0.5 D2=1 D3+=1.5 for the 1-grams only"},
        "protocol": {"max_length": T, "prefix_token": "\\n", "context_len": 1},
        "check": model_check(chunks),
        "orders": {},
    }
    print("check", out["check"], flush=True)
    for n in ORDERS:
        arpa = WORK / f"o{n}.arpa"
        cmd = [str(KENLM_BIN / "lmplz"), "-o", str(n), "-S", "1G", "-T", str(WORK) + "/"]
        r = subprocess.run(cmd, stdin=corpus.open(), stdout=arpa.open("w"), stderr=subprocess.PIPE, text=True)
        fallback = False
        if r.returncode != 0:
            cmd.append("--discount_fallback")
            subprocess.run(cmd, stdin=corpus.open(), stdout=arpa.open("w"), stderr=subprocess.PIPE,
                           text=True, check=True)
            fallback = True
        res = kn_protocols(arpa, chunks)
        res["discount_fallback"] = fallback
        out["orders"][str(n)] = res
        print(n, {k: round(v["byte_ppl"], 4) for k, v in res.items() if isinstance(v, dict)},
              "fallback" if fallback else "", flush=True)
        arpa.unlink()
    # Rolling with the order matched to the context: a character with k characters of
    # context is scored by the order-(k+1) model, whose top order holds raw counts, up to
    # order N. In a single order-N model a truncated context falls to the lower orders, which
    # hold continuation counts (built for backing off, not for predicting alone).
    out["rolling_order_matched"] = {}
    for top in (6, 7, 8):
        nll = cnt = 0.0
        for c, k in out["orders"][str(top)]["rolling"]["count_by_context"].items():
            order = min(int(c) + 1, top)
            nll += out["orders"][str(order)]["rolling"]["nats_by_context"][c] * k
            cnt += k
        out["rolling_order_matched"][str(top)] = {"byte_ppl": math.exp(nll / cnt), "nats": nll / cnt}
    print("order-matched rolling", out["rolling_order_matched"], flush=True)
    out["wall_seconds"] = time.time() - t0
    OUT.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
