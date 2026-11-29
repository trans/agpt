"""Where the d64/L2 model keeps the suffix tree: three diagnostics on trained checkpoints.

(a) Direct path. The embedding decoded straight through the final LayerNorm and the output
    head, softmax(out(LN(E[x]))), against the corpus bigram p(. | x): KL, character-frequency
    weighted, and the share of the bigram's information over the unigram it carries,
    1 - KL(bigram || direct) / KL(bigram || unigram). The full model on one-character
    contexts is the same comparison through every layer.
(b) Logit lens. The residual stream at the last position of 16-character training windows,
    tapped after the embedding, after each attention sub-block and after each layer, decoded
    with the final LayerNorm and the output head (and, for the one-character contexts, each
    component's own logits with the final LayerNorm frozen at the full residual's mean and
    scale). Against each suffix-tree depth k (the
    corpus distribution of the next character after the last k characters, k = 0..6) on the
    windows whose 6-character suffix occurs at least 30 times: mean KL(p_k || q_tap), also
    less the Miller-Madow bias (m - 1)/(2n) of the empirical p_k. And
    the reach: for each offset j (j = 0 the newest character), the mean KL between a tap's
    decoded distribution and the same with the character j back replaced by a unigram draw.
(c) Suffix against prefix. Pairs of training windows that share their last k characters
    (and differ just before them) against pairs that share their first k (and differ just
    after): the cosine distance of the final residual (after the final LayerNorm) at the last
    position and the Jensen-Shannon divergence of the predictions, k = 1..12, with random
    pairs as the baseline.

Weight points: the seed and one-pass-gap's conventional runs after 1, 4 and 16 epochs (the
noise test's). CPU, float32.

    python3 rnd/tree-in-weights/probe.py      # writes rnd/tree-in-weights/probe.json
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/tools"))
from agpt_ppl import AGPTModel, build_vocab, load_model, rope_apply  # noqa: E402

CORPUS = "data/.splits/4fa9aec1db6b3aea/train_corpus.txt"
VOCAB = "data/input.txt"
OPG = "rnd/one-pass-gap"
WEIGHTS = [
    ("seed", "rnd/cudax-d16-linear-mass-rerun/seeds/shake-d64L2-h4-dff256-d16-seed42.model"),
    ("cv-e1", f"{OPG}/20261115T013742-cv-e1-lr0-006/checkpoint.model"),    # rolling 6.940
    ("cv-e4", f"{OPG}/20261115T020008-cv-e4-lr0-006/checkpoint.model"),    # rolling 5.476
    ("cv-e16", f"{OPG}/20261115T015547-cv-e16-lr0-006/checkpoint.model"),  # rolling 4.854
]
T = 16
K_LENS = 6          # suffix depths 0..6 in the logit lens
MIN_COUNT = 30      # the 6-character suffix's occurrences, for a window to enter (b)
N_LENS = 20000      # windows sampled for (b)
N_REACH = 4000      # windows for the reach
N_PAIRS = 3000      # pairs per k and kind in (c)
PAIR_KS = list(range(1, 13))
MULT = np.uint64(0x100000001B3)


def kl_rows(p, logq):
    """KL(p || q) per row; p rows sum to 1 (zeros allowed), logq log-probabilities."""
    with np.errstate(divide="ignore", invalid="ignore"):
        lp = np.where(p > 0, np.log(p), 0.0)
    return (p * (lp - logq)).sum(-1)


def suffix_keys(tok, k):
    """For each corpus position i >= k-1: a key of the k characters ending at i (exact for k <= 8)."""
    n = tok.size
    h = np.zeros(n - k + 1, dtype=np.uint64)
    for j in range(k):
        c = tok[j:j + n - k + 1].astype(np.uint64)
        h = (h << np.uint64(8)) | c if k <= 8 else h * MULT + c + np.uint64(1)
    return h  # h[m] is the string tok[m : m + k], ending at position m + k - 1


def suffix_dists(tok, V, k, ends):
    """The corpus next-character distribution after the k characters ending at each position in
    `ends`, and its count. k = 0 is the unigram."""
    n = tok.size
    if k == 0:
        c = np.bincount(tok[1:], minlength=V).astype(np.float64)
        return np.broadcast_to(c / c.sum(), (ends.size, V)).copy(), np.full(ends.size, n - 1)
    h = suffix_keys(tok, k)[: n - k]          # strings ending at k-1 .. n-2 (each has a next char)
    nxt = tok[k:]                             # the character after each
    uniq, inv = np.unique(h, return_inverse=True)
    pair = inv.astype(np.int64) * V + nxt
    pu, pc = np.unique(pair, return_counts=True)
    want = inv[ends - (k - 1)]               # key ids of the asked positions
    wu, winv = np.unique(want, return_inverse=True)
    sel = np.isin(pu // V, wu)
    rows = np.searchsorted(wu, pu[sel] // V)
    dense = np.zeros((wu.size, V))
    np.add.at(dense, (rows, pu[sel] % V), pc[sel])
    cnt = dense.sum(1)
    return dense[winv] / cnt[winv, None], cnt[winv]


def taps(model, ids):
    """Residual stream at every position: after the embedding, then for each layer after its
    attention sub-block and after the layer. Mirrors AGPTLayer.forward."""
    B, L = ids.shape
    cos, sin = model.rope_cos[:L], model.rope_sin[:L]
    x = model.tok_emb(ids)
    out = {"emb": x}
    for li, layer in enumerate(model.layers):
        H, HD = layer.n_heads, layer.head_dim
        h = layer.ln1(x)
        q = layer.wq(h).view(B, L, H, HD).transpose(1, 2)
        kk = layer.wk(h).view(B, L, H, HD).transpose(1, 2)
        v = layer.wv(h).view(B, L, H, HD).transpose(1, 2)
        q = rope_apply(q, cos.view(1, 1, L, HD), sin.view(1, 1, L, HD))
        kk = rope_apply(kk, cos.view(1, 1, L, HD), sin.view(1, 1, L, HD))
        s = (q @ kk.transpose(-2, -1)) / math.sqrt(HD)
        s = s.masked_fill(torch.triu(torch.ones(L, L, dtype=torch.bool), 1), float("-inf"))
        a = (F.softmax(s, -1) @ v).transpose(1, 2).reshape(B, L, -1)
        x = x + layer.wo(a)
        out[f"L{li + 1}.attn"] = x
        x = x + layer.l2(F.relu(layer.l1(layer.ln2(x))))
        out[f"L{li + 1}"] = x
    return out


def decode(model, x):
    return F.log_softmax(model.out_head(model.final_ln(x)), -1)


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    char_to_id, V = build_vocab(str(ROOT / VOCAB))
    text = (ROOT / CORPUS).read_text(encoding="utf-8", errors="replace")
    tok = np.array([char_to_id.get(c, 0) for c in text], dtype=np.int64)
    n = tok.size
    n_starts = n - T - 1
    rng = np.random.default_rng(0)
    tok_t = torch.from_numpy(tok)
    uni = np.bincount(tok, minlength=V) / n

    # (a) bigram
    big = np.zeros((V, V))
    np.add.at(big, (tok[:-1], tok[1:]), 1)
    freq = big.sum(1)
    big_p = big / np.maximum(freq, 1)[:, None]
    w_a = freq / freq.sum()
    kl_uni = float((w_a * kl_rows(big_p, np.log(uni)[None, :])).sum())

    # (b) windows and their suffix distributions at the last position
    starts = rng.choice(n_starts, size=N_LENS, replace=False)
    ends = starts + T - 1
    suf = [suffix_dists(tok, V, k, ends) for k in range(K_LENS + 1)]
    keep = suf[K_LENS][1] >= MIN_COUNT
    print(f"(b) {keep.sum()} of {N_LENS} windows have a {K_LENS}-char suffix seen >= {MIN_COUNT} times", flush=True)
    ids_b = tok_t[torch.from_numpy(starts[keep])[:, None] + torch.arange(T)[None, :]]
    reach_starts = rng.choice(n_starts, size=N_REACH, replace=False)
    ids_r = tok_t[torch.from_numpy(reach_starts)[:, None] + torch.arange(T)[None, :]]
    repl = torch.from_numpy(rng.choice(V, size=(T, N_REACH), p=uni))

    # (c) pairs
    pairs = {}
    for kind in ("suffix", "prefix"):
        for k in PAIR_KS:
            # suffix: windows share chars [T-k, T) and differ at T-k-1; prefix: share [0, k), differ at k
            off = T - k if kind == "suffix" else 0
            h = suffix_keys(tok, k)[off: off + n_starts]   # key of the k chars starting at start + off
            b = tok[(T - k - 1 if kind == "suffix" else k) + np.arange(n_starts)]
            order = np.argsort(h, kind="stable")
            hs, bs = h[order], b[order]
            # adjacent windows in a key group with a different boundary character
            ok = np.nonzero((hs[1:] == hs[:-1]) & (bs[1:] != bs[:-1]))[0]
            pick = rng.choice(ok, size=min(N_PAIRS, ok.size), replace=False)
            pairs[(kind, k)] = (order[pick], order[pick + 1])
    rand_pairs = (rng.choice(n_starts, N_PAIRS), rng.choice(n_starts, N_PAIRS))

    def window_ids(s):
        return tok_t[torch.from_numpy(np.asarray(s))[:, None] + torch.arange(T)[None, :]]

    out = dict(corpus=CORPUS, T=T, kl_bigram_vs_unigram=kl_uni, lens_windows=int(keep.sum()),
               lens_min_count=MIN_COUNT, points={})
    for wname, wpath in WEIGHTS:
        t0 = time.perf_counter()
        mc, sd = load_model(str(ROOT / wpath))
        mc["seq_len"] = T
        model = AGPTModel(mc, sd, device="cpu").eval()
        res = {}
        # (a)
        direct = decode(model, model.tok_emb.weight).numpy().astype(np.float64)
        one = decode(model, taps(model, torch.arange(V).view(V, 1))["L2"])[:, 0].numpy().astype(np.float64)
        kd = float((w_a * kl_rows(big_p, direct)).sum())
        # the embedding's own share of the final logits on one-character contexts, with the final
        # LayerNorm's mean and scale frozen at the full residual's: logits = sum over components
        t1 = taps(model, torch.arange(V).view(V, 1))
        r = t1["L2"][:, 0]
        sig = (r.var(-1, unbiased=False, keepdim=True) + model.final_ln.eps).sqrt()
        g, b = model.final_ln.weight, model.final_ln.bias
        comps = {"emb": t1["emb"][:, 0], "L1": (t1["L1"] - t1["emb"])[:, 0], "L2": (t1["L2"] - t1["L1"])[:, 0]}
        base_logit = model.out_head(b.expand(V, -1))
        attrib = {}
        for cn, c in comps.items():
            lg = model.out_head.weight @ (g * (c - c.mean(-1, keepdim=True)) / sig).T
            lq = F.log_softmax(lg.T + base_logit, -1).numpy().astype(np.float64)
            kc = float((w_a * kl_rows(big_p, lq)).sum())
            attrib[cn] = dict(kl=kc, share=1 - kc / kl_uni)
        k1 = float((w_a * kl_rows(big_p, one)).sum())
        res["a"] = dict(kl_direct=kd, kl_full_model_one_char=k1, share_direct=1 - kd / kl_uni,
                        share_full_model_one_char=1 - k1 / kl_uni, frozen_ln_component_alone=attrib)
        # (b) lens
        tp = taps(model, ids_b)
        lens = {}
        for name, x in tp.items():
            lq = decode(model, x[:, -1]).numpy().astype(np.float64)
            lens[name] = [float(kl_rows(suf[k][0][keep], lq).mean()) for k in range(K_LENS + 1)]
        res["b_lens_kl_by_depth"] = lens
        # Miller-Madow: the plug-in KL(p_hat || q) overstates KL(p || q) by about (m - 1) / (2 n)
        mm = [float((((suf[k][0][keep] > 0).sum(1) - 1) / (2 * suf[k][1][keep])).mean()) for k in range(K_LENS + 1)]
        res["b_lens_bias_by_depth"] = mm
        res["b_lens_kl_by_depth_corrected"] = {nm: [v - b for v, b in zip(vals, mm)] for nm, vals in lens.items()}
        # (b) reach
        base = {nm: decode(model, x[:, -1]) for nm, x in taps(model, ids_r).items()}
        reach = {nm: [] for nm in base}
        for j in range(T):
            ids2 = ids_r.clone()
            ids2[:, T - 1 - j] = repl[j]
            for nm, x in taps(model, ids2).items():
                lq = decode(model, x[:, -1])
                reach[nm].append(float((base[nm].exp() * (base[nm] - lq)).sum(-1).mean()))
        res["b_reach_kl_by_offset"] = reach
        # (c)
        def dist(a_s, b_s):
            xa = model.final_ln(taps(model, window_ids(a_s))["L2"][:, -1])
            xb = model.final_ln(taps(model, window_ids(b_s))["L2"][:, -1])
            cosd = float((1 - F.cosine_similarity(xa, xb, dim=-1)).mean())
            pa, pb = F.softmax(model.out_head(xa), -1), F.softmax(model.out_head(xb), -1)
            m = 0.5 * (pa + pb)
            js = 0.5 * ((pa * (pa / m).log()).sum(-1) + (pb * (pb / m).log()).sum(-1))
            return cosd, float(js.mean())
        rc, rj = dist(*rand_pairs)
        geo = dict(random=dict(cos_dist=rc, js=rj))
        for kind in ("suffix", "prefix"):
            geo[kind] = {}
            for k in PAIR_KS:
                c, j = dist(*pairs[(kind, k)])
                geo[kind][k] = dict(cos_dist=c, js=j, pairs=int(pairs[(kind, k)][0].size))
        res["c_geometry"] = geo
        out["points"][wname] = dict(weights=wpath, **res)
        lf = lens["L2"]
        print(f"{wname}: (a) direct share {res['a']['share_direct']:.3f}, full one-char "
              f"{res['a']['share_full_model_one_char']:.3f} | (b) final KL by depth "
              + " ".join(f"{v:.3f}" for v in lf)
              + f" | (c) cos suffix k=4 {geo['suffix'][4]['cos_dist']:.3f} prefix k=4 "
              f"{geo['prefix'][4]['cos_dist']:.3f} random {rc:.3f} | {time.perf_counter() - t0:.0f}s", flush=True)
        (Path(__file__).resolve().parent / "probe.json").write_text(json.dumps(out, indent=1) + "\n")
    print("wrote probe.json")


if __name__ == "__main__":
    main()
