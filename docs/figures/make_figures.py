#!/usr/bin/env python3
"""Figures for docs/paper-final.md, drawn from numbers in the experiment record.

Run from the project root (CPU; the first run computes the sharing curve in a few seconds,
~0.4 GB):
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 python3 docs/figures/make_figures.py
Writes docs/figures/<name>.pdf (for the LaTeX version) and <name>.png (for the Markdown
draft). Figure 1, the diagram, will be drawn in TikZ.

Sources, by figure:
  2 one_pass_vs_steps   rnd/one-pass-gap (the paper's Table 1) and rnd/sharing-vs-updates §4
  3 grouping_cost       rnd/context-tree-orientation, attention control (the paper's Table 2)
  4 sharing_vs_steps    the corpus's counts (as rnd/sharing-vs-updates/sharing.py, checked
                        against its sharing.json); plan costs from rnd/one-pass-gap, and the
                        partitions' positions from its v2_units logs
  5 sharing_by_T_corpus rnd/sharing-vs-updates/depth_t128.json and corpus_size.json
  6 equivalent_batch    rnd/sharing-vs-updates README (random windows' scores) and
                        step_noise.json (d_eff); packed plans' scores from rnd/one-pass-gap;
                        pd = 3's step error from step_noise_partitions.json
  7 model_reads_suffix  rnd/tree-in-weights/probe.json
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RND = ROOT / "rnd"

# Palette: the validated categorical slots 1-3 (blue, orange, aqua), one per entity in every
# figure, plus grays for references. Orange and aqua sit below 3:1 on white, so every series
# also has a distinct marker and a direct label.
RANDOM, TRIE, SUFFIX = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#f2f2f2"
EPOCHS = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]  # ordinal blue ramp, steps 250-700

plt.rcParams.update({
    "font.size": 8.5, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#9c9c9c", "axes.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "lines.linewidth": 1.5, "lines.markersize": 5,
    "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})
ONE = (4.6, 2.9)   # single panel, inches
TWO = (6.5, 2.6)   # two panels side by side


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print("wrote", name)


def plain_log_axis(ax, axis, ticks, fmt="{:g}"):
    loc = FixedLocator(ticks)
    f = FuncFormatter(lambda v, _: fmt.format(v))
    if axis == "x":
        ax.xaxis.set_major_locator(loc), ax.xaxis.set_major_formatter(f), ax.xaxis.set_minor_locator(NullLocator())
    else:
        ax.yaxis.set_major_locator(loc), ax.yaxis.set_major_formatter(f), ax.yaxis.set_minor_locator(NullLocator())


def label(ax, x, y, text, color=INK2, **kw):
    ax.annotate(text, (x, y), fontsize=7.5, color=color, **kw)


def knee(ax, lo=1463, hi=8279, text=True):
    ax.axvspan(lo, hi, color=BAND, zorder=0, lw=0)
    if text:
        ax.text((lo * hi) ** 0.5, 1.0, "knee", transform=ax.get_xaxis_transform(), ha="center",
                va="top", fontsize=7.5, color=INK2)


# ---------------------------------------------------------------- Figure 4's curve (cached)
def sharing_curve():
    cache = HERE / "data" / "sharing_curve.json"
    if cache.exists():
        return json.loads(cache.read_text())
    sys.path.insert(0, str(ROOT / "src/tools"))
    from trie_plan import prefix_keys
    T, P = 16, 16953872
    W = P // T
    tok = np.frombuffer((ROOT / "data/.splits/4fa9aec1db6b3aea/train_corpus.txt").read_bytes(), dtype=np.uint8)
    keys = prefix_keys(tok, W, T)
    N = np.concatenate([np.unique(keys[d], return_counts=True)[1] for d in range(T)]).astype(np.float64)
    del keys
    save_ = N.sum() - N.size

    def kept(S):
        D = S * -np.expm1(N * np.log1p(-1.0 / S)) if S > 1 else np.ones_like(N)
        return float((N.sum() - D.sum()) / save_), float(np.maximum(N - S, 0).sum() / save_)

    S_grid = sorted({int(round(s)) for s in np.logspace(0, np.log10(W), 80)} | {65, 518, 1463, 8279, 12675, 65000})
    rows = [(S, *kept(S)) for S in S_grid]
    ref = json.loads((RND / "sharing-vs-updates/sharing.json").read_text())
    for p in ref["plans"]:  # the same computation as sharing.py: must agree
        r, f = kept(p["steps"])
        assert abs(r - p["random_kept"]) < 1e-3 and abs(f - p["floor_kept"]) < 1e-3, p["steps"]
    out = {"source": "data/.splits/4fa9aec1db6b3aea/train_corpus.txt, every window start, T=16",
           "windows": W, "events": P, "trie_saving": int(save_),
           "rows": [{"steps": S, "random_kept": r, "floor_kept": f} for S, r, f in rows]}
    cache.parent.mkdir(exist_ok=True)
    cache.write_text(json.dumps(out, indent=1) + "\n")
    return out


# ---------------------------------------------------------------- Figure 2
def fig_one_pass_vs_steps():
    rnd_ = [(65, 12.56), (1463, 5.18), (8279, 4.83), (12615, 4.83)]
    trie = [(65, 15.73, "pd = 1"), (1463, 9.65, "pd = 2"), (12675, 7.81, "pd = 3"), (58721, 6.74, "pd = 4")]
    fig, ax = plt.subplots(figsize=ONE)
    knee(ax)
    ax.plot(*zip(*rnd_), color=RANDOM, marker="o", label="random batches")
    ax.plot([t[0] for t in trie], [t[1] for t in trie], color=TRIE, marker="s", label="trie units")
    for s, p, name in trie:
        label(ax, s, p, name, color=INK2, xytext=(4, 4), textcoords="offset points")
    label(ax, 12615, 4.83, "random batches", xytext=(7, -3), textcoords="offset points")
    label(ax, 58721, 6.74, "trie units", xytext=(-14, -13), textcoords="offset points")
    ax.set_xscale("log"), ax.set_yscale("log")
    plain_log_axis(ax, "x", [10, 100, 1000, 10000, 100000], "{:,.0f}")
    plain_log_axis(ax, "y", [4, 5, 6, 8, 10, 12, 16])
    ax.set_xlim(30, 2e5), ax.set_ylim(4.3, 18)
    ax.set_xlabel("optimizer steps per pass"), ax.set_ylabel("byte perplexity after one pass")
    ax.legend(loc="upper right")
    save(fig, "one_pass_vs_steps")


# ---------------------------------------------------------------- Figure 3
def fig_grouping_cost():
    sp = [(1, 0.91), (2, 0.79), (4, 0.67), (8, 0.60), (16, 0.59)]
    pr = [(1, 0.09), (2, 0.28), (4, 0.19), (8, 0.06), (16, -0.02), (32, -0.06)]
    fig, ax = plt.subplots(figsize=ONE)
    ax.axhline(0, color=INK2, lw=0.8, zorder=1)
    ax.plot(*zip(*sp), color=SUFFIX, marker="^", label="suffix-tree groups − prefix-trie groups")
    ax.plot(*zip(*pr), color=TRIE, marker="s", label="prefix-trie groups − random windows")
    label(ax, 16, 0.59, "suffix tree − prefix trie", xytext=(-60, 8), textcoords="offset points")
    label(ax, 32, -0.06, "prefix trie − random", xytext=(-75, -12), textcoords="offset points")
    ax.set_xscale("log", base=2)
    plain_log_axis(ax, "x", [1, 2, 4, 8, 16, 32])
    ax.set_ylim(-0.2, 1.05)
    ax.set_xlabel("passes"), ax.set_ylabel("difference in nats (higher is worse)")
    ax.legend(loc="upper right")
    save(fig, "grouping_cost")


# ---------------------------------------------------------------- Figure 4
def fig_sharing_vs_steps():
    c = sharing_curve()
    S = [r["steps"] for r in c["rows"]]
    P, sv = c["events"], c["trie_saving"]
    kept = lambda pos: 100 * (P - pos) / sv  # noqa: E731
    fig, ax = plt.subplots(figsize=(ONE[0], ONE[1] + 0.75))
    knee(ax, text=False)
    ax.plot(S, [100 * r["random_kept"] for r in c["rows"]], color=RANDOM, label="random batches (formula)")
    ax.plot(S, [100 * r["floor_kept"] for r in c["rows"]], color=INK2, ls="--", lw=1.2, label="floor, any schedule")
    meas = [(65, 12.72e6), (1463, 14.89e6), (12675, 15.98e6)]
    ax.plot([m[0] for m in meas], [kept(m[1]) for m in meas], ls="none", marker="o", mfc="white",
            mec=RANDOM, mew=1.2, ms=6, label="random batches (counted)")
    # Partitions, counted from the trainer's own unit logs (rnd/one-pass-gap/v2_units, epoch 1): pd=1 computes
    # every distinct context once (all of the sharing); pd=3 computes 23,822 positions more than the full trie.
    parts = [(65, 100.0, "pd = 1"), (12675, kept(P - sv + 23822), "pd = 3")]
    ax.plot([q[0] for q in parts], [q[1] for q in parts], ls="none", marker="D", ms=4.5, color=TRIE,
            label="partitions (counted)")
    label(ax, 65, 100.0, "pd = 1", xytext=(-6, -12), textcoords="offset points")
    label(ax, 12675, parts[1][1], "pd = 3", xytext=(6, 2), textcoords="offset points")
    packed = [(9.18e6, "packed, 97%"), (9.90e6, "packed, 88%"), (11.71e6, "packed, 65%")]
    ax.plot([12675] * 3, [kept(g[0]) for g in packed], ls="none", marker="s", ms=4.5, color=TRIE, mfc="white",
            mew=1.2, label="packed schedules")
    for (pos, name), dy in zip(packed, (-8, -3, -3)):
        label(ax, 12675, kept(pos), name, xytext=(6, dy), textcoords="offset points")
    ax.plot([1], [100], ls="none", marker="o", color=INK2, ms=4)
    label(ax, 1, 100, "full trie", xytext=(7, 1), textcoords="offset points")
    ax.set_xscale("log")
    plain_log_axis(ax, "x", [1, 10, 100, 1000, 10000, 100000, 1000000], "{:,.0f}")
    ax.set_xlim(0.8, 1.6e6), ax.set_ylim(0, 108)
    ax.set_xlabel("optimizer steps per pass"), ax.set_ylabel("sharing kept, % of the full trie's")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, columnspacing=1.2)
    fig.tight_layout()
    save(fig, "sharing_vs_steps")


# ---------------------------------------------------------------- Figure 5
def fig_sharing_by_T_corpus():
    d = json.loads((RND / "sharing-vs-updates/depth_t128.json").read_text())["at_T"]
    Ts = [16, 32, 64, 128]
    c = json.loads((RND / "sharing-vs-updates/corpus_size.json").read_text())["runs"]
    pg = [r for r in c if r["label"].startswith("pg19-first-")]
    chars = [r["windows"] / 1e6 for r in pg]
    fig, (a, b) = plt.subplots(1, 2, figsize=TWO)
    a.plot(Ts, [100 * d[str(t)]["full"] for t in Ts], color=TRIE, marker="s", label="full trie")
    a.plot(Ts, [100 * d[str(t)]["random"]["4096"] for t in Ts], color=RANDOM, marker="o", label="random, 4,096 windows")
    a.plot(Ts, [100 * d[str(t)]["random"]["84"] for t in Ts], color=RANDOM, marker="o", mfc="white", ls="--",
           label="random, 84 windows")
    for key, name in (("full", "full trie"), ("4096", "4,096 windows"), ("84", "84 windows")):
        v = d["128"]["full"] if key == "full" else d["128"]["random"][key]
        label(a, 128, 100 * v, name, xytext=(6, -3), textcoords="offset points")
    a.set_xscale("log", base=2), a.set_yscale("log")
    plain_log_axis(a, "x", Ts)
    a.set_xlim(13, 420)
    plain_log_axis(a, "y", [0.5, 1, 2, 5, 10, 20, 50])
    a.set_ylim(0.5, 70)
    a.set_xlabel("window length T (characters)"), a.set_ylabel("positions saved, %")
    a.set_title("(a) by window length, Tiny Shakespeare", fontsize=8.5, loc="left")
    a.legend(loc="upper right")
    b.plot(chars, [100 * r["at_T"]["16"]["full"] for r in pg], color=TRIE, marker="s", label="full trie, T = 16")
    b.plot(chars, [100 * r["at_T"]["32"]["full"] for r in pg], color=TRIE, marker="s", mfc="white", ls="--",
           label="full trie, T = 32")
    b.plot(chars, [100 * r["at_T"]["16"]["random"]["84"] for r in pg], color=RANDOM, marker="o",
           label="random, 84 windows, T = 16")
    label(b, chars[-1], 100 * pg[-1]["at_T"]["16"]["full"], "T = 16", xytext=(-14, 6), textcoords="offset points")
    label(b, chars[-1], 100 * pg[-1]["at_T"]["32"]["full"], "T = 32", xytext=(-14, 6), textcoords="offset points")
    label(b, chars[-1], 100 * pg[-1]["at_T"]["16"]["random"]["84"], "84 windows", xytext=(-40, 6),
          textcoords="offset points")
    b.set_xscale("log")
    plain_log_axis(b, "x", [1, 3, 10, 30], "{:g}M")
    b.set_ylim(0, 100)
    b.set_xlabel("corpus size (characters)"), b.set_ylabel("positions saved, %")
    b.set_title("(b) by corpus size, PG-19", fontsize=8.5, loc="left")
    b.legend(loc="upper left")
    fig.tight_layout(w_pad=2.5)
    save(fig, "sharing_by_T_corpus")


# ---------------------------------------------------------------- Figure 6
def fig_equivalent_batch():
    rnd_ = [(1, 7.938), (2, 6.969), (5, 6.107), (10, 5.534), (21, 5.253), (42, 4.997), (84, 4.827)]
    noise = json.loads((RND / "sharing-vs-updates/step_noise.json").read_text())["points"]
    plans = [("84", "65% kept", 5.387, 14.8), ("335", "88% kept", 5.864, 6.7), ("1338", "97% kept", 6.341, 3.8)]
    fig, ax = plt.subplots(figsize=ONE)
    ax.plot(*zip(*rnd_), color=RANDOM, marker="o", label="random windows, 12,675 steps")
    for i, (key, name, score, b) in enumerate(plans):
        d = [noise[w]["plans"][key]["deff"] for w in ("seed", "cv-e1", "cv-e4", "cv-e16")]
        lo, hi = 84 / max(d), 84 / min(d)
        ax.plot([lo, hi], [score, score], color=TRIE, lw=1.2, solid_capstyle="butt")
        ax.plot([lo, hi], [score, score], ls="none", marker="|", color=TRIE, ms=6)
        ax.plot([b], [score], ls="none", marker="s", color=TRIE, mec="white", mew=1.0, ms=6,
                label="packed schedules" if i == 0 else None)
        label(ax, hi, score, name, xytext=(5, -3), textcoords="offset points")
    # the trainer's partition at pd = 3: step error against random batches of the same step count
    part = json.loads((RND / "sharing-vs-updates/step_noise_partitions.json").read_text())["points"]
    d = [part[w]["plans"]["pd3"]["deff_step"] for w in ("seed", "cv-e1", "cv-e4", "cv-e16")]
    lo, hi, score, b = 84 / max(d), 84 / min(d), 7.81, 1.1
    ax.plot([lo, hi], [score, score], color=TRIE, lw=1.2, solid_capstyle="butt")
    ax.plot([lo, hi], [score, score], ls="none", marker="|", color=TRIE, ms=6)
    ax.plot([b], [score], ls="none", marker="D", color=TRIE, mec="white", mew=1.0, ms=6, label="partition, pd = 3")
    label(ax, hi, score, "99.7% kept", xytext=(5, -3), textcoords="offset points")
    ax.set_xscale("log"), ax.set_yscale("log")
    plain_log_axis(ax, "x", [1, 2, 5, 10, 20, 50, 100])
    plain_log_axis(ax, "y", [5, 6, 7, 8], "{:.0f}")
    ax.set_xlim(0.7, 120), ax.set_ylim(4.6, 8.6)
    ax.set_xlabel("windows per step (random), or 84 / step error (grouped)")
    ax.set_ylabel("byte perplexity after one pass")
    ax.legend(loc="upper right")
    save(fig, "equivalent_batch")


# ---------------------------------------------------------------- Figure 7
def fig_model_reads_suffix():
    pts = json.loads((RND / "tree-in-weights/probe.json").read_text())["points"]
    fig, (a, b) = plt.subplots(1, 2, figsize=TWO)
    names = {"seed": "initial", "cv-e1": "1 epoch", "cv-e4": "4 epochs", "cv-e16": "16 epochs"}
    for col, (w, name) in zip(EPOCHS, names.items()):
        kl = np.array(pts[w]["b_reach_kl_by_offset"]["L2"])
        a.plot(range(len(kl)), kl, color=col, marker="o", ms=3.5, lw=1.3, label=name)
    label(a, 3, pts["cv-e16"]["b_reach_kl_by_offset"]["L2"][3], "16 epochs", xytext=(6, 2),
          textcoords="offset points")
    label(a, 10, pts["seed"]["b_reach_kl_by_offset"]["L2"][10], "initial", xytext=(0, 6), textcoords="offset points")
    a.set_yscale("log")
    plain_log_axis(a, "y", [0.001, 0.01, 0.1, 1, 10])
    a.set_ylim(2e-4, 12)
    a.set_xticks([0, 2, 4, 6, 8, 10, 12, 14])
    a.set_xlabel("characters back (0 = newest)"), a.set_ylabel("change in prediction, KL (nats)")
    a.set_title("(a) what each character changes", fontsize=8.5, loc="left")
    a.legend(loc="upper right", ncols=2)
    g = pts["cv-e16"]["c_geometry"]
    ks = sorted(int(k) for k in g["suffix"])
    b.axhline(g["random"]["cos_dist"], color=INK2, ls="--", lw=1.0, label="random pairs")
    b.plot(ks, [g["prefix"][str(k)]["cos_dist"] for k in ks], color=TRIE, marker="s", ms=4,
           label="share their first k")
    b.plot(ks, [g["suffix"][str(k)]["cos_dist"] for k in ks], color=SUFFIX, marker="^", ms=4,
           label="share their last k")
    label(b, 12, g["prefix"]["12"]["cos_dist"], "first k", xytext=(-24, -12), textcoords="offset points")
    label(b, 12, g["suffix"]["12"]["cos_dist"], "last k", xytext=(-24, 6), textcoords="offset points")
    b.set_ylim(0, 1.0)
    b.set_xticks([1, 2, 4, 6, 8, 10, 12])
    b.set_xlabel("characters two windows share, k"), b.set_ylabel("cosine distance of final states")
    b.set_title("(b) which windows look alike", fontsize=8.5, loc="left")
    b.legend(loc="center right")
    fig.tight_layout(w_pad=2.5)
    save(fig, "model_reads_suffix")


if __name__ == "__main__":
    fig_one_pass_vs_steps()
    fig_grouping_cost()
    fig_sharing_vs_steps()
    fig_sharing_by_T_corpus()
    fig_equivalent_batch()
    fig_model_reads_suffix()
