"""looped-layer (2026-12-16): does the looped layer's update settle?

For each checkpoint, every target of the 10 held-out chunks with its 16 preceding
characters (as agpt_fixed_token_perplexity scores them), the residual stream at the last
position is tapped after each layer (each loop, for a tied model) and decoded through the
final LayerNorm and the output head. Per tap k:
  - fixed-token PPL of the decoded prediction (the score if the model stopped after k loops);
  - the mean relative step |x_k - x_(k-1)| / |x_(k-1)| (x_0 = the embedding);
  - the mean KL(final prediction || tap k's).
The last tap's PPL reproduces result.json's agpt_fixed_token_perplexity. The final LayerNorm
and head are trained on the last tap only, so an early tap's PPL is what that decoder makes
of it.

Run from the project root (CPU, a few minutes):
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 python3 rnd/looped-layer/loop_probe.py RUN_DIR ...
Writes rnd/looped-layer/loop_probe.json.
"""
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, "src/tools")
import agpt_ppl

SPLIT = Path("data/.splits/4fa9aec1db6b3aea")
D = 16
c2i, V = agpt_ppl.build_vocab("data/input.txt")
windows, targets = [], []
for p in sorted((SPLIT / "heldout_chunks").glob("chunk_*.txt")):
    toks = [c2i[c] for c in p.read_text(encoding="utf-8") if c in c2i]
    for i in range(D, len(toks)):
        windows.append(toks[i - D:i])
        targets.append(toks[i])
windows = torch.tensor(windows)
targets = torch.tensor(targets)


def probe(run):
    cfg, sd = agpt_ppl.load_model(f"{run}/checkpoint.model")
    m = agpt_ppl.AGPTModel(cfg, sd, device="cpu").eval()
    L = len(m.layers)
    nll = torch.zeros(L + 1, dtype=torch.float64)
    step = torch.zeros(L + 1, dtype=torch.float64)
    kl = torch.zeros(L + 1, dtype=torch.float64)
    with torch.no_grad():
        for s in range(0, len(targets), 512):
            ids, tgt = windows[s:s + 512], targets[s:s + 512]
            x = m.tok_emb(ids)
            cos, sin = m.rope_cos[:D], m.rope_sin[:D]
            taps = [x[:, -1]]
            for layer in m.layers:
                x = layer(x, cos, sin)
                taps.append(x[:, -1])
            logps = [F.log_softmax(m.out_head(m.final_ln(t)), dim=-1) for t in taps]
            fin = logps[-1]
            for k, lp in enumerate(logps):
                nll[k] += -lp.gather(1, tgt[:, None]).sum().double()
                kl[k] += (fin.exp() * (fin - lp)).sum().double()
                if k:
                    step[k] += ((taps[k] - taps[k - 1]).norm(dim=-1) / taps[k - 1].norm(dim=-1)).sum().double()
    n = len(targets)
    rec = json.load(open(f"{run}/result.json"))["metrics"]["agpt_fixed_token_perplexity"]
    out = dict(layers=L, targets=n, result_json_fixed=rec,
               ppl=[math.exp(v / n) for v in nll.tolist()],
               rel_step=[v / n for v in step.tolist()], kl_to_final=[v / n for v in kl.tolist()])
    print(run, f"final {out['ppl'][-1]:.4f} (result.json {rec:.4f})", flush=True)
    for k in range(L + 1):
        print(f"  tap {k:2d} ppl {out['ppl'][k]:8.4f} step {out['rel_step'][k]:.4f} kl {out['kl_to_final'][k]:.4f}")
    return out


res = {r.rstrip("/"): probe(r.rstrip("/")) for r in sys.argv[1:]}
Path(__file__).with_name("loop_probe.json").write_text(json.dumps(res, indent=1) + "\n")
