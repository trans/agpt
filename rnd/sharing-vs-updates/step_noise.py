"""Step-gradient noise of one-pass-gap's packed plans against random batches, at fixed weights.

For each weight point and plan, computes every step's gradient over one pass (the step's
event-mean loss, as agpt_minibatch_train.py trains it) and reports

    n_p   = (1/S) sum_s E_s |g_s - G|^2      the per-event noise energy of the plan's steps
    deff  = n_p / n_random                    the noise multiplier of section 3 of the README
    B_noise (windows) = n_random / (T |G|^2)  McCandlish et al.'s simple noise scale

E_s is step s's events and G the full gradient (every event once a pass, so the same for every
plan). Random placement gives E|g_s - G|^2 = tr(Sigma)/E_s, so n_p does not depend on step size.
n_p is computed from sum_s E_s |g_s|^2 - P |G|^2 (sum_s E_s g_s = P G), in float64.

The plans are the trainer's own first pass: random windows (torch.randperm, seed 42, 84 windows
a step: `mb84`) and `trie_plan: packed` with piece_max 84, 335, 1338 and 12,675 steps (`tq84`,
`tq335`, `tq1338`, trie_plan_seed 1). The model is in float32.

Added 2026-12-29: the trainer's partitions, `pdK` (`trie_plan: pd`, one unit a step: pd1, pd3), and
packed plans with their own step count, `pkMxS` (pk260833x65 is one-pass-gap's equal-size packing at
pd=1's 65 steps). Their steps are unequal, so each plan also gets `step_mse` = (1/S) sum_s |g_s - G|^2,
every step counted once as the optimizer sees it, and `deff_step`, its ratio to random batches with
the same number of steps (n_random S / P). For equal steps deff_step = deff.

    python3 rnd/sharing-vs-updates/step_noise.py --plans random,pd1,pk260833x65,pd3 \
        --out rnd/sharing-vs-updates/step_noise_partitions.json

    python3 rnd/sharing-vs-updates/step_noise.py --out rnd/sharing-vs-updates/step_noise.json
    # smoke test, CPU, a slice, with a direct two-pass check of n_p:
    python3 rnd/sharing-vs-updates/step_noise.py --out X.json --device cpu --max-chars 20000 --check
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/tools"))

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
FULL_STEPS = 12675
WINDOWS = 84


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-chars", type=int, default=0, help="a corpus slice (smoke tests)")
    ap.add_argument("--plans", default="random,84,335,1338")
    ap.add_argument("--weights", default=",".join(w for w, _ in WEIGHTS))
    ap.add_argument("--check", action="store_true", help="also compute n_p directly, storing every g_s")
    args = ap.parse_args()

    import os
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from agpt_minibatch_train import TOKEN_CAP, TriePlanner
    from agpt_ppl import AGPTModel, build_vocab, load_model

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    char_to_id, V = build_vocab(str(ROOT / VOCAB))
    text = (ROOT / CORPUS).read_text(encoding="utf-8", errors="replace")
    if args.max_chars:
        text = text[: args.max_chars]
    tokens = torch.tensor([char_to_id.get(c, 0) for c in text], dtype=torch.long)
    n_starts = tokens.numel() - T - 1
    P = n_starts * T
    # 12,675 steps on the full corpus; on a slice, as many as keep ~1,338 events a step
    n_steps = FULL_STEPS if not args.max_chars else max(2, round(FULL_STEPS * n_starts / 1059617))
    tokens_dev = tokens.to(device)
    offsets = torch.arange(T + 1, device=device).view(1, T + 1)
    pos = torch.arange(T, device=device, dtype=torch.int32).view(1, T)

    plans = {}
    for name in args.plans.split(","):
        t0 = time.perf_counter()
        if name == "random":
            g = torch.Generator().manual_seed(42)  # the trainer's first pass
            perm = torch.randperm(n_starts, generator=g)
            bounds = list(range(0, n_starts, WINDOWS)) + [n_starts]
            plans[name] = dict(kind="random", perm=perm.to(device), bounds=bounds, n_steps=len(bounds) - 1,
                               desc=f"random windows, {WINDOWS} a step (mb84's first pass)")
        else:
            if name.startswith("pd"):      # the trainer's partition: one unit a step (pd1, pd3)
                exp = dict(trie_plan="pd", trie_plan_depth=int(name[2:]))
            elif name.startswith("pk"):    # packed with its own step count: pk260833x65
                pm, st = name[2:].split("x")
                exp = dict(trie_plan="packed", trie_plan_piece_max=int(pm), trie_plan_steps=int(st))
            else:
                exp = dict(trie_plan="packed", trie_plan_piece_max=int(name), trie_plan_steps=n_steps)
            planner = TriePlanner(exp, tokens, n_starts, T)
            plan = planner.epoch(with_cost=False)
            planner.keys = planner.unit_of_event = None  # not needed after the pass is built
            plans[name] = dict(kind="packed", planner=planner, plan=plan, n_steps=plan["n_steps"],
                               sw_i=torch.from_numpy(plan["sw_i"]).to(device),
                               sw_bits=torch.from_numpy(plan["sw_bits"]).to(device), desc=planner.desc)
            ev = np.asarray(plan["step_events"])
            assert int(ev.sum()) == P, (int(ev.sum()), P)
            plans[name]["desc"] += f"; events a step {int(ev.min())}..{int(ev.max())}"
        print(f"plan {name}: {plans[name]['desc']}: {plans[name]['n_steps']} steps, "
              f"built in {time.perf_counter() - t0:.1f}s", flush=True)

    def steps(model, pl):
        """Yield (events, loss sum, flat gradient of the step's event-mean loss) for every step."""
        params = list(model.parameters())

        def flat():
            return torch.cat([p.grad.reshape(-1) for p in params]).double()

        if pl["kind"] == "random":
            perm, bounds = pl["perm"], pl["bounds"]
            for i0, i1 in zip(bounds[:-1], bounds[1:]):
                model.zero_grad(set_to_none=True)
                chunks = tokens_dev[perm[i0:i1].view(-1, 1) + offsets]
                logits = model(chunks[:, :T])
                ce = F.cross_entropy(logits.reshape(-1, V), chunks[:, 1:].reshape(-1), reduction="none")
                ce.mean().backward()
                yield ce.numel(), ce.detach().double().sum(), flat()
            return
        planner, plan, sw_i, sw_bits = pl["planner"], pl["plan"], pl["sw_i"], pl["sw_bits"]
        off, step_events, nb = plan["off"], plan["step_events"], len(planner.blens)
        for s in range(plan["n_steps"]):
            model.zero_grad(set_to_none=True)
            E = step_events[s]
            lsum = torch.zeros((), device=device, dtype=torch.float64)
            for b, Lb in enumerate(planner.blens):
                a, z = off[s * nb + b], off[s * nb + b + 1]
                cap = max(1, TOKEN_CAP // Lb)
                for j in range(a, z, cap):
                    ii = sw_i[j:min(z, j + cap)]
                    chunks = tokens_dev[ii.view(-1, 1) + offsets[:, :Lb + 1]]
                    logits = model(chunks[:, :Lb])
                    ce = F.cross_entropy(logits.reshape(-1, V), chunks[:, 1:].reshape(-1),
                                         reduction="none").view(-1, Lb)
                    m = ((sw_bits[j:min(z, j + cap)].view(-1, 1) >> pos[:, :Lb]) & 1).to(ce.dtype)
                    ls = (ce * m).sum()
                    (ls / E).backward()
                    lsum += ls.detach().double()
            yield E, lsum, flat()

    out = dict(corpus=CORPUS, max_chars=args.max_chars, T=T, n_starts=n_starts, events=P,
               device=str(device), torch=torch.__version__, points={})
    for wname in args.weights.split(","):
        wpath = dict(WEIGHTS)[wname]
        mc, sd = load_model(str(ROOT / wpath))
        mc["seq_len"] = T
        model = AGPTModel(mc, sd, device="cpu").to(device)
        model.train()
        n_params = sum(p.numel() for p in model.parameters())
        res = {}
        for name, pl in plans.items():
            t0 = time.perf_counter()
            sEg = torch.zeros(n_params, dtype=torch.float64, device=device)
            sEgg = torch.zeros((), dtype=torch.float64, device=device)
            sg = torch.zeros(n_params, dtype=torch.float64, device=device)
            sgg = torch.zeros((), dtype=torch.float64, device=device)
            sL = torch.zeros((), dtype=torch.float64, device=device)
            sE, S, kept = 0, 0, []
            for E, lsum, g in steps(model, pl):
                sEg += E * g
                sEgg += E * g.dot(g)
                sg += g
                sgg += g.dot(g)
                sL += lsum
                sE += E
                S += 1
                if args.check:
                    kept.append((E, g.float().cpu()))
            if device.type == "cuda":
                torch.cuda.synchronize()
            assert int(sE) == P, (sE, P)
            G = sEg / P
            G2 = G.dot(G).item()
            n_p = (sEgg.item() - P * G2) / S
            # each step counted once, as the optimizer sees it: (1/S) sum_s |g_s - G|^2
            mse = (sgg.item() - 2 * G.dot(sg).item() + S * G2) / S
            r = dict(steps=S, mean_events=sE / S, loss=sL.item() / P, G2=G2, noise_per_event=n_p, step_mse=mse,
                     seconds=time.perf_counter() - t0, G=G.cpu())
            if args.check:
                Gc = G.cpu()
                direct = sum(E * (g.double() - Gc).pow(2).sum().item() for E, g in kept) / S
                r["noise_per_event_direct"] = direct
                del kept
            res[name] = r
            print(f"{wname} {name}: loss {r['loss']:.6f} |G|^2 {G2:.6g} noise/event {n_p:.6g}"
                  + (f" (direct {r['noise_per_event_direct']:.6g})" if args.check else "")
                  + f" {S} steps {r['seconds']:.1f}s", flush=True)
        ref = res.get("random")
        G_ref = ref["G"] if ref is not None else None
        point = dict(weights=wpath, n_params=n_params, plans={})
        for name, r in res.items():
            G = r.pop("G")
            if ref is not None:
                r["G_rel_diff_vs_random"] = ((G - G_ref).norm() / G_ref.norm()).item()
                r["deff"] = r["noise_per_event"] / ref["noise_per_event"]
                # against random batches with this plan's step count (their step error is n_random S / P)
                r["deff_step"] = r["step_mse"] / (ref["noise_per_event"] * r["steps"] / P)
            point["plans"][name] = r
        if ref is not None:
            bn = ref["noise_per_event"] / (T * ref["G2"])  # windows
            point["B_noise_windows"] = bn
            for name, r in point["plans"].items():
                B = r["mean_events"] / T  # windows a step
                # McCandlish et al.: a step's worth relative to a random batch of the same size
                r["step_worth_vs_random"] = (1 + bn / B) / (1 + r["deff"] * bn / B)
                r["equivalent_random_windows"] = B / r["deff"]
            print(f"{wname}: B_noise {bn:.1f} windows; deff "
                  + ", ".join(f"{n} {point['plans'][n]['deff']:.3f}" for n in point["plans"]), flush=True)
        out["points"][wname] = point
        Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
