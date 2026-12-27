"""
d4_part1_compare.py
===================
Deliverable 4, part 1: paired comparison (same seeds) of the critic trained on trajectory
states only ("current") and on the mixture ("mixed"), N = 144, VR, on the frozen test set.

Inputs: the runs.json written by reevaluate_zhl_B.py for both variants, and (for the budget
check) the summary.json of both sweeps:
    python -u reevaluate_zhl_B.py --runs_dir sweep_results_zhl_pi_B/runs --out reevaluation_B
    python -u reevaluate_zhl_B.py --runs_dir sweep_results_zhl_pi_B_mixed/runs --out reevaluation_B_mixed
    python -u d4_part1_compare.py
(if you reran the current variant, pass --current reevaluation_B_trajectory/runs.json and
 --current_sweep sweep_results_zhl_pi_B_trajectory/summary.json)
Output: d4_part1/comparison.txt and d4_part1/table.tex
"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--current", default=os.path.join("reevaluation_B", "runs.json"))
ap.add_argument("--mixed", default=os.path.join("reevaluation_B_mixed", "runs.json"))
ap.add_argument("--current_sweep", default=os.path.join("sweep_results_zhl_pi_B", "summary.json"))
ap.add_argument("--mixed_sweep", default=os.path.join("sweep_results_zhl_pi_B_mixed", "summary.json"))
ap.add_argument("--N", type=int, default=144)
ap.add_argument("--loss", default="VR")
ap.add_argument("--out", default="d4_part1")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
OUT = open(os.path.join(args.out, "comparison.txt"), "w")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); OUT.write(s + "\n"); OUT.flush()


def load(path):
    with open(path) as f:
        rows = json.load(f)["rows"]
    return {r["seed"]: r for r in rows if r["loss"] == args.loss and r["N"] == args.N}


def load_sweep(path):
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return {int(r["seed"]): r for r in json.load(f)
                if r.get("critic_loss") == args.loss and int(r["N"]) == args.N}


cur, mix = load(args.current), load(args.mixed)
seeds = sorted(set(cur) & set(mix))
if not seeds:
    raise SystemExit("no common seeds for this N and loss")
log(f"N={args.N}, {args.loss}, seeds {seeds}; differences are mixed - current per seed "
    f"(mean +- s.d. over seeds)\n")

METRICS = [  # key, label, scale, unit, "lower is better"?
    ("gap", "cost gap J_N(psi_hat)-J_N(psi_REF)", 1, "", True),
    ("l2_occ", "L2 occupancy", 1e-4, "1e-4", True),
    ("rel_occ", "relative error occupancy", 1, "", True),
    ("l2_own", "L2 own paths", 1e-4, "1e-4", True),
    ("l2_cov", "L2 coverage", 1, "", True),
    ("l2_trade", "L2 trading region", 1e-4, "1e-4", True),
    ("l2_band", "L2 boundary band", 1e-4, "1e-4", True),
    ("l2_outside_band", "L2 outside band", 1e-4, "1e-4", True),
    ("mean_signed_occ", "mean signed error occ", 1e-4, "1e-4", None),
    ("missed_trade", "missed trades", 0.01, "%", True),
    ("false_trade", "false trades", 0.01, "%", True),
    ("critic_value_l2", "critic value error", 1, "", True),
    ("critic_grad_l2", "critic d/dphi error", 1, "", True),
]
tex = []
for key, lab, sc, unit, lower in METRICS:
    if not all(key in cur[s] and key in mix[s] for s in seeds):
        continue
    c = np.array([cur[s][key] for s in seeds], float) / sc
    m = np.array([mix[s][key] for s in seeds], float) / sc
    d = m - c
    sd = lambda v: v.std(ddof=1) if len(v) > 1 else float("nan")
    better = "" if lower is None else f"  (better in {int(np.sum(d < 0) if lower else np.sum(d > 0))}/{len(d)} seeds)"
    u = f" [{unit}]" if unit else ""
    log(f"{lab + u:42s} current {c.mean():9.4f}+-{sd(c):.4f}   mixed {m.mean():9.4f}+-{sd(m):.4f}   "
        f"diff {d.mean():+9.4f}+-{sd(d):.4f}{better}")
    log("    per seed: " + ", ".join(f"s{s}: {a:.4f} -> {b:.4f}" for s, a, b in zip(seeds, c, m)))
    tex.append(f"{lab}{u} & ${c.mean():.3g}\\pm{sd(c):.2g}$ & ${m.mean():.3g}\\pm{sd(m):.2g}$ & "
               f"${d.mean():+.3g}\\pm{sd(d):.2g}$ \\\\")

# Monte Carlo uncertainty of the gap difference (both gaps on the same 2000 paths; the bound
# below ignores their positive correlation, so it is conservative)
gc = np.array([cur[s]["gap_ci95"] for s in seeds]); gm = np.array([mix[s]["gap_ci95"] for s in seeds])
log(f"\nMonte Carlo 95% half-width of the per-seed gap difference (conservative, ignores the "
    f"correlation between the two gaps): " + ", ".join(f"s{s}: {np.hypot(a, b):.4f}" for s, a, b in zip(seeds, gc, gm)))

# budget check from the sweep summaries
cs, ms = load_sweep(args.current_sweep), load_sweep(args.mixed_sweep)
if cs and ms:
    log("\nbudget (per seed, current -> mixed):")
    for s in seeds:
        if s in cs and s in ms:
            a, b = cs[s], ms[s]
            log(f"  seed {s}: simulated transitions {a['n_env']} -> {b['n_env']} "
                f"({100 * (b['n_env'] / a['n_env'] - 1):+.2f}%), critic updates {a['n_critic_updates']} -> "
                f"{b['n_critic_updates']}, training time {a['wall_clock_seconds']:.0f} -> "
                f"{b['wall_clock_seconds']:.0f} s (boundary search {b.get('pool_seconds', 0):.0f} s), "
                f"returned iterate k = {a['best_k']} -> {b['best_k']}, boundary found for "
                f"{100 * (b.get('pool_valid_mean') or 0):.0f}% of candidates")
else:
    log("\n(sweep summaries not found: budget check skipped)")

with open(os.path.join(args.out, "table.tex"), "w") as f:
    f.write("% D4 part 1: current vs mixed-state sampling, N=%d, %s, seeds %s; mean +- seed s.d.\n"
            "% metric & current & mixed & mixed - current (paired)\n" % (args.N, args.loss, seeds)
            + "\n".join(tex) + "\n")
log(f"\nwritten {args.out}/comparison.txt, table.tex")
