"""layers-per-depth (2026-12-15): the generalization gap on one scale.

Fixed-token PPL (16 characters of context for every target, agpt_ppl.fixed_window_ppl,
as result.json's agpt_fixed_token_perplexity) per checkpoint, on the 10 held-out chunks
and on 10 chunks of the training text of the same length at evenly spaced offsets. The
training loss in train.log averages over contexts of 1 to 16 characters, so it can't be
set against the fixed-token held-out score; this puts both on the same footing. The
held-out scores reproduce result.json's agpt_fixed_token_perplexity.

Run from the project root (CPU, a few minutes):
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 python3 rnd/layers-per-depth/gap.py \
        rnd/noise-cadence/20261122T070358-mb-e16-lr0-006 rnd/noise-cadence/20261122T085748-mb-e16-s43-lr0-006 \
        rnd/layers-per-depth/2026121*-s4?
Writes rnd/layers-per-depth/gap.json.
"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, "src/tools")
import agpt_ppl

SPLIT = Path("data/.splits/4fa9aec1db6b3aea")
held = [p.read_text(encoding="utf-8") for p in sorted((SPLIT / "heldout_chunks").glob("chunk_*.txt"))]
train = (SPLIT / "train_corpus.txt").read_text(encoding="utf-8")
L = len(held[0])
offs = [int(k * (len(train) - L) / 9) for k in range(10)]
trchunks = [train[o:o + L] for o in offs]
c2i, V = agpt_ppl.build_vocab("data/input.txt")


def score(model, chunks):
    nll = n = 0
    for t in chunks:
        toks = [c2i[c] for c in t if c in c2i]
        p, k, _, _ = agpt_ppl.fixed_window_ppl(model, toks, 16, 0, "cpu", 256)
        nll += math.log(p) * k
        n += k
    return math.exp(nll / n)


out = {}
for r in sys.argv[1:]:
    r = r.rstrip("/")
    cfg, sd = agpt_ppl.load_model(f"{r}/checkpoint.model")
    m = agpt_ppl.AGPTModel(cfg, sd, device="cpu")
    h = score(m, held)
    t = score(m, trchunks)
    rec = json.load(open(f"{r}/result.json"))["metrics"]["agpt_fixed_token_perplexity"]
    out[r] = dict(held=h, train=t, gap_nats=math.log(h) - math.log(t), result_json_fixed=rec)
    print(r, f"held {h:.4f} (result.json {rec:.4f}) train {t:.4f} gap {math.log(h) - math.log(t):+.4f}",
          flush=True)
Path(__file__).with_name("gap.json").write_text(json.dumps(out, indent=1) + "\n")
