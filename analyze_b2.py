"""
Analysis of the A2 sweep on BENCHMARK B (sell-only, psi >= 0): ZHL-inspired VR critic +
analytical Hamiltonian policy iteration, evaluated against the PDE reference psi_B.
The Benchmark-B counterpart of analyze_a2.py -- the same tables and figures where they
exist for B, with the same function names and layouts, plus the B-specific ones.

Same as analyze_a2.py:
  print_sample_sizes          the K's used
  print_summary_table         VR runs: L2_occ, L2_cov, rel_err, RMS psi_B, RMS psi_hat, gap
  grouped_means               seed-averaged per N (VR)
  print_cost_table            cost and gap vs psi_B with 95% CIs
  print_convergence_table     policy iteration of the base run, k by k
  print_critic_check          critic w(0,0,1) vs simulated cost vs w_B
  plot_reward_grid            -J(pi_k) per policy iteration
  plot_critic_loss_grid       critic TD loss during training
  plot_error_heatmap          |psi_hat - psi_B| over (t, X) + test-point density
  stratified_error_by_region  L2 error per X-region
  reevaluate_on_core_range    coverage error with X in [X_MIN, X_MAX] only
Replaced (no exact discrete optimum exists for B):
  print_cost_decomposition    J_N(psi_hat) - w_B = [J_N(psi_hat) - J_N(psi_B)] + [J_N(psi_B) - w_B]
                              (instead of e_RL + e_disc)
New for B:
  print_reference_terms       J_N(psi_B) and w_B per N
  print_trade_region_table    error in trade / no-trade region and boundary band, false and
                              missed trades
  print_critic_error_table    critic value and d/dphi against the reference
  compare_vr_td               VR vs TD for ONE configuration (default N = 72, seed 0): table
                              + figure; the TD loss was only run as a check on B

Only the VR runs enter the main tables; TD runs are used only in compare_vr_td.
Base run: VR, N = 144, seed 0 (same as for Benchmark A).

Run from the folder with the B results (sweep_results_zhl_pi_B/):   %run analyze_b2.py
Tables -> analysis_b2/tables.tex, figures -> analysis_b2/, printed output ->
analysis_b2/analysis_output.txt.
"""

import os
import io
import json
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt

from benchmark_tantankov import X_MIN, X_MAX, T_HORIZON, KAPPA

RESULTS_DIR = "sweep_results_zhl_pi_B"
RUNS_DIR = os.path.join(RESULTS_DIR, "runs")
OUT_DIR = "analysis_b2"
os.makedirs(OUT_DIR, exist_ok=True)

BASE_TAG = "VR_N144_seed0"
TD_COMPARE = (72, 0)                 # (N, seed) of the single VR-vs-TD comparison
EPS_REF_POLICY = 4e-5                # reference policy error (self-convergence, B1)
EPS_REF_VALUE = 5e-4                 # reference value error at (0,0,1)
LOSS_ORDER = {"VR": 0, "TD": 1}


# ============================================================================
# Loading
# ============================================================================
def _sac_tag(loss, N, seed):
    return f"{loss}_N{N}_seed{seed}"


_B_TAG = {}   # short tag -> file tag


def load_all():
    rows = []
    for fn in sorted(os.listdir(RUNS_DIR)):
        if not fn.endswith(".json"):
            continue
        with open(os.path.join(RUNS_DIR, fn)) as f:
            r = json.load(f)
        tag = _sac_tag(r["critic_loss"], r["N"], r["seed"])
        _B_TAG[tag] = r["tag"]
        r["file_tag"] = r["tag"]
        r["tag"] = tag
        r["loss"] = r["critic_loss"]
        r["relative_error"] = r.get("relative_error", float("nan"))
        r["gap_mean"] = r.get("gap_ref_mean_diff", float("nan"))
        r["gap_ci95"] = r.get("gap_ref_ci95_halfwidth", float("nan"))
        r["cost_mean"] = r.get("cost_mean_cost", float("nan"))
        r["cost_ci95"] = r.get("cost_ci95_halfwidth", float("nan"))
        rows.append(r)
    return rows


def load_reference_terms():
    p = os.path.join(RESULTS_DIR, "reference_terms.json")
    if not os.path.exists(p):
        return {}
    with open(p) as f:
        return {int(k): v for k, v in json.load(f).items()}


def load_run_npz(tag):
    if not _B_TAG:
        load_all()
    return np.load(os.path.join(RUNS_DIR, f"{_B_TAG[tag]}.npz"))


def _key(r):
    return (LOSS_ORDER.get(r["loss"], 9), r["N"], r["seed"])


def _sorted(rows):
    return sorted(rows, key=_key)


def _f(v, fmt="8.4f"):
    return f"{float('nan') if v is None else v:{fmt}}"


def _e(v):
    return f"{float('nan') if v is None else v:.2e}"


def _tex_e(v):
    """1.23e-04 -> $1.23\\cdot10^{-4}$"""
    if v is None or not np.isfinite(v):
        return "--"
    m, e = f"{v:.2e}".split("e")
    return f"${m}\\cdot10^{{{int(e)}}}$"


def _pm(s):
    return "$" + s.replace("+-", r" \pm ") + "$"


_LATEX = []


def _latex_table(caption, label, header, rows, align):
    lines = [r"\begin{table}[h!]", r"\centering", rf"\begin{{tabular}}{{{align}}}",
             r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for row in rows:
        lines.append(r"\midrule" if row == "MIDRULE" else " & ".join(str(c) for c in row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", rf"\caption{{{caption}}}",
              rf"\label{{{label}}}", r"\end{table}", ""]
    _LATEX.append("\n".join(lines))


def _with_midrules(rows, keys):
    out, last = [], None
    for row, k in zip(rows, keys):
        if last is not None and k != last:
            out.append("MIDRULE")
        out.append(row)
        last = k
    return out


# ============================================================================
# Sample sizes
# ============================================================================
def print_sample_sizes(rows):
    r = rows[0]
    k_run = sorted({x.get("num_outer_run", len(x.get("outer_iterations", []))) for x in rows})
    print("Sample sizes (K's) used in this sweep, per run:")
    print(f"  policy iterations (outer loop):  up to 10 (actually run: {k_run})")
    print(f"  critic steps per iteration:       {r.get('critic_steps', 6000)} "
          f"(batch 64 windows + 64 terminal points)")
    print(f"  window length h0:                 {r.get('h0_hours', 12)} hours")
    print("  validation paths for J(pi_k):     200 (fixed, psi_B-paths)")
    print("  unregularized-cost rollouts:      1000")
    print("  paired-cost-gap paths:            1000 (against the reference psi_B)")
    print("  policy-error test points:         1000 (occupancy of psi_B + coverage each)")
    print("  reference J_N(psi_B):             2000 paths per N")
    print(f"  reference accuracy:               policy ~{EPS_REF_POLICY:.0e}, w_B(0,0,1) ~{EPS_REF_VALUE:.0e}")


# ============================================================================
# Summary tables (VR)
# ============================================================================
def print_summary_table(rows):
    rows = _sorted(rows)
    print(f"{'tag':18s} {'L2_occ':>9s} {'L2_cov':>9s} {'rel_err':>8s} "
          f"{'rms(psi_B)':>10s} {'rms(psi_hat)':>12s} {'gap':>8s} {'L2/eps_ref':>10s}")
    tex = []
    for r in rows:
        ratio = r["l2_occupancy"] / EPS_REF_POLICY
        print(f"{r['tag']:18s} {_e(r['l2_occupancy']):>9s} {_e(r['l2_coverage']):>9s} "
              f"{_f(r['relative_error'])} {_e(r.get('rms_psi_star_occ')):>10s} "
              f"{_e(r.get('rms_psi_hat_occ')):>12s} {_f(r['gap_mean'])} {ratio:10.0f}")
        tex.append([r["N"], r["seed"], _tex_e(r["l2_occupancy"]), _tex_e(r["l2_coverage"]),
                    f"{r['relative_error']:.3f}", _tex_e(r.get("rms_psi_star_occ")),
                    _tex_e(r.get("rms_psi_hat_occ")), f"{r['gap_mean']:.4f}"])
    _latex_table("A2 on Benchmark B (sell-only), VR critic: all runs, errors against the PDE "
                 "reference policy $\\psi_B$ (10 policy iterations of 6000 critic steps per run). "
                 f"The reference policy error is about ${EPS_REF_POLICY:.0e}$.".replace("e-05", "\\cdot10^{-5}"),
                 "tab:b2-full-sweep",
                 ["$N$", "seed", r"$L^2_{\mathrm{occ}}$", r"$L^2_{\mathrm{cov}}$", "rel.\\ err.",
                  r"RMS $\psi_B$", r"RMS $\hat\psi$", "gap"],
                 _with_midrules(tex, [r["N"] for r in rows]), "rrrrrrrr")


def grouped_means(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["N"]].append(r)
    print(f"{'N':>5s} {'n_seeds':>7s} {'L2_occ':>9s} {'rel_err':>8s} {'gap':>8s} {'sd(gap)':>8s}")
    tex = []
    for N, rs in sorted(groups.items()):
        l2 = np.nanmean([r["l2_occupancy"] for r in rs])
        rel = np.nanmean([r["relative_error"] for r in rs])
        g = [r["gap_mean"] for r in rs]
        sd = np.std(g, ddof=1) if len(g) > 1 else float("nan")
        print(f"{N:5d} {len(rs):7d} {_e(l2):>9s} {rel:8.4f} {np.mean(g):8.4f} {sd:8.4f}")
        tex.append([N, len(rs), _tex_e(l2), f"{rel:.3f}", f"{np.mean(g):.4f}", f"{sd:.4f}"])
    _latex_table("A2 on Benchmark B, VR critic: seed-averaged results per $N$ "
                 "(sd: sample standard deviation of the gap over seeds).", "tab:b2-grouped",
                 ["$N$", "seeds", r"$L^2_{\mathrm{occ}}$", "rel.\\ err.", "gap", "sd(gap)"],
                 tex, "rrrrrr")


def print_cost_table(rows):
    rows = _sorted(rows)
    print(f"{'tag':18s} {'cost':>16s} {'gap vs psi_B':>16s} {'train[s]':>9s}")
    tex = []
    for r in rows:
        c = f"{r['cost_mean']:.3f}+-{r['cost_ci95']:.3f}"
        g = f"{r['gap_mean']:.4f}+-{r['gap_ci95']:.4f}"
        print(f"{r['tag']:18s} {c:>16s} {g:>16s} {r['wall_clock_seconds']:9.0f}")
        tex.append([r["N"], r["seed"], _pm(c), _pm(g), f"{r['wall_clock_seconds']:.0f}"])
    _latex_table("A2 on Benchmark B, VR critic: unregularized cost and paired cost gap "
                 "$J_N(\\hat\\psi)-J_N(\\psi_B)$ against the reference policy on 1000 common "
                 "paths (95\\% CI).", "tab:b2-costs",
                 ["$N$", "seed", "cost", r"gap vs $\psi_B$", "train [s]"],
                 _with_midrules(tex, [r["N"] for r in rows]), "rrrrr")


# ============================================================================
# Reference terms and the cost decomposition (replaces e_RL + e_disc)
# ============================================================================
def print_reference_terms(terms):
    if not terms:
        print("(reference_terms.json not found)")
        return
    print(f"{'N':>5s} {'J_N(psi_B)':>18s} {'w_B(0,0,1)':>11s} {'J_N - w_B':>10s}")
    tex = []
    for N in sorted(terms):
        t = terms[N]
        d = t["J_ref_mean"] - t["w_B"]
        print(f"{N:5d} {t['J_ref_mean']:9.4f} +- {t['J_ref_ci95']:.4f} {t['w_B']:11.4f} {d:10.4f}")
        tex.append([N, f"${t['J_ref_mean']:.4f} \\pm {t['J_ref_ci95']:.4f}$", f"{t['w_B']:.4f}",
                    f"{d:.4f}"])
    print("NOTE: J_N(psi_B) is estimated on independent paths; if |J_N - w_B| is inside the CI,")
    print("      the discretisation effect of executing psi_B on the N-grid is not resolved.")
    _latex_table("Benchmark B reference terms per $N$: the cost $J_N(\\psi_B)$ of the reference "
                 "policy executed on the $N$-step grid (2000 paths, 95\\% CI) and the PDE value "
                 "$w_B(0,0,1)$.", "tab:b2-reference-terms",
                 ["$N$", r"$J_N(\psi_B)$", r"$w_B(0,0,1)$", r"$J_N(\psi_B)-w_B$"], tex, "rrrr")


def print_cost_decomposition(rows, terms):
    """J_N(psi_hat) - w_B = gap + (J_N(psi_B) - w_B), per run and per N."""
    if not terms:
        print("(reference_terms.json not found)")
        return
    rows = _sorted(rows)
    print(f"{'tag':18s} | {'gap (RL vs ref)':>18s} | {'J_N(psi_B)-w_B':>14s} | {'total':>8s}")
    cells = defaultdict(list)
    for r in rows:
        d = terms[r["N"]]["J_ref_mean"] - terms[r["N"]]["w_B"] if r["N"] in terms else float("nan")
        print(f"{r['tag']:18s} | {r['gap_mean']:8.4f} +- {r['gap_ci95']:.4f} | {d:14.4f} | "
              f"{r['gap_mean'] + d:8.4f}")
        cells[r["N"]].append(r["gap_mean"])
    tex = []
    for N in sorted(cells):
        d = terms[N]["J_ref_mean"] - terms[N]["w_B"] if N in terms else float("nan")
        m = float(np.mean(cells[N]))
        sd = float(np.std(cells[N], ddof=1)) if len(cells[N]) > 1 else float("nan")
        tex.append([N, f"{m:.4f}", f"{sd:.4f}", f"{d:.4f}", f"{m + d:.4f}"])
    _latex_table("A2 on Benchmark B: decomposition of the cost error, seed-averaged. "
                 "$J_N(\\hat\\psi)-w_B = [J_N(\\hat\\psi)-J_N(\\psi_B)] + [J_N(\\psi_B)-w_B]$: the "
                 "first term is the paired gap (learning error against the reference), the second "
                 "the effect of executing the continuous-time reference on the $N$-grid. There is no "
                 "exact discrete optimum for Benchmark B, so the Benchmark-A split $e_{\\rm RL}+e_{\\rm disc}$ "
                 "is not available.", "tab:b2-decomposition",
                 ["$N$", "mean gap", "sd", r"$J_N(\psi_B)-w_B$", "total"], tex, "rrrrr")


# ============================================================================
# New for B: trade / no-trade region
# ============================================================================
def print_trade_region_table(rows):
    rows = _sorted(rows)
    print(f"{'tag':18s} {'trade':>6s} {'band':>6s} {'L2 trade':>9s} {'L2 notrd':>9s} "
          f"{'L2 band':>9s} {'L2 out':>9s} {'false':>6s} {'missed':>7s}")
    tex = []
    for r in rows:
        print(f"{r['tag']:18s} {r.get('frac_trade_occ', np.nan):6.2f} {r.get('frac_band_occ', np.nan):6.2f} "
              f"{_e(r.get('l2_occ_trade')):>9s} {_e(r.get('l2_occ_notrade')):>9s} "
              f"{_e(r.get('l2_occ_band')):>9s} {_e(r.get('l2_occ_outside_band')):>9s} "
              f"{r.get('false_trade_rate', np.nan):6.1%} {r.get('missed_trade_rate', np.nan):7.1%}")
        tex.append([r["N"], r["seed"], f"{r.get('frac_trade_occ', np.nan):.2f}",
                    f"{r.get('frac_band_occ', np.nan):.2f}", _tex_e(r.get("l2_occ_trade")),
                    _tex_e(r.get("l2_occ_notrade")), _tex_e(r.get("l2_occ_band")),
                    f"{100 * r.get('false_trade_rate', np.nan):.1f}\\%",
                    f"{100 * r.get('missed_trade_rate', np.nan):.1f}\\%"])
    _latex_table("A2 on Benchmark B, VR critic: occupancy policy error split by region. "
                 "Trade: $\\psi_B>10^{-4}$; band: within $\\pm0.02$ in $\\varphi$ of the no-trade "
                 "boundary; false trades: $\\hat\\psi>10^{-4}$ where $\\psi_B\\le10^{-4}$; missed "
                 "trades: $\\hat\\psi\\le10^{-4}$ where $\\psi_B>10^{-4}$.", "tab:b2-regions",
                 ["$N$", "seed", "frac.\\ trade", "frac.\\ band", r"$L^2$ trade", r"$L^2$ no-trade",
                  r"$L^2$ band", "false", "missed"],
                 _with_midrules(tex, [r["N"] for r in rows]), "rrrrrrrrr")


def missed_trade_detail(tag):
    """How large is psi_B where the agent misses trades? (small psi_B = slow selling tail)"""
    d = load_run_npz(tag)
    ref, hat = d["occ_psi_star"], d["occ_psi_hat"]
    trade = ref > 1e-4
    missed = trade & (hat <= 1e-4)
    if not missed.any():
        print(f"{tag}: no missed trades")
        return
    print(f"{tag}: median psi_B in missed states {np.median(ref[missed]):.2e} "
          f"(all trade states {np.median(ref[trade]):.2e}); "
          f"missed among psi_B > 1e-3: {np.mean(hat[ref > 1e-3] <= 1e-4):.1%}")


def print_critic_error_table(rows):
    rows = _sorted(rows)
    print(f"{'tag':18s} {'critic w0':>10s} {'w_B(0,0,1)':>10s} {'value L2':>9s} {'rms w':>8s} "
          f"{'grad L2':>9s} {'rms w_phi':>9s}")
    tex = []
    for r in rows:
        print(f"{r['tag']:18s} {r.get('critic_critic_w0', np.nan):10.4f} {r.get('critic_w_B0', np.nan):10.4f} "
              f"{_e(r.get('critic_value_l2_occ')):>9s} {r.get('critic_value_rms_w_occ', np.nan):8.3f} "
              f"{_e(r.get('critic_grad_l2_occ')):>9s} {r.get('critic_grad_rms_wphi_occ', np.nan):9.3f}")
        tex.append([r["N"], r["seed"], f"{r.get('critic_critic_w0', np.nan):.4f}",
                    _tex_e(r.get("critic_value_l2_occ")), _tex_e(r.get("critic_grad_l2_occ"))])
    _latex_table("A2 on Benchmark B, VR critic: critic value $w_\\xi(0,0,1)$ (reference "
                 "$w_B(0,0,1)=1.0212$) and $L^2$ errors of the critic and of its $\\varphi$-derivative "
                 "against the reference on the occupancy set. The critic of the discrete method "
                 "approximates the discrete-time value, so part of the difference is time "
                 "discretisation.", "tab:b2-critic",
                 ["$N$", "seed", r"$w_\xi(0,0,1)$", r"$L^2$ value", r"$L^2$ $\partial_\varphi$"],
                 _with_midrules(tex, [r["N"] for r in rows]), "rrrrr")


# ============================================================================
# Same as A: convergence and critic check
# ============================================================================
def print_convergence_table(rows, tag=BASE_TAG):
    run = [r for r in rows if r["tag"] == tag]
    if not run:
        print(f"(run {tag} not found)")
        return
    r = run[0]
    it = r["outer_iterations"]
    print(f"{tag}: returned policy pi_{r.get('best_k')} (lowest simulated cost)")
    print(f"{'k':>2s} | {'phi spread':>10s} | {'critic w(0,0,1)':>15s} {'J(pi_k)':>9s} | "
          f"{'pi_k+1: rel.err':>15s} {'gap':>18s} {'change':>7s}")
    tex = []
    for o in it:
        extra = f"   (pi_1 vs closed form: {o['pi1_rel_error']:.3f})" if "pi1_rel_error" in o else ""
        print(f"{o['k']:2d} | {o.get('phi_noise', float('nan')):10.3f} | {o['w0_critic']:15.4f} "
              f"{o['cost_pi_k']:9.4f} | {o['rel_policy_error']:15.3f} {o['gap']:9.4f} +- "
              f"{o['gap_ci95']:6.4f} {o['policy_change']:7.3f}{extra}")
        tex.append([o["k"], f"{o.get('phi_noise', float('nan')):.3f}", f"{o['w0_critic']:.4f}",
                    f"{o['cost_pi_k']:.4f}", o["k"] + 1, f"{o['rel_policy_error']:.3f}",
                    f"${o['gap']:.4f} \\pm {o['gap_ci95']:.4f}$", f"{o['policy_change']:.3f}"])
    pi1 = it[0].get("pi1_rel_error") if it else None
    cap = ("A2 policy iteration on Benchmark B, base run (" + tag.replace("_", ", ") + "). Columns "
           "2--4 refer to the evaluation of $\\pi_k$; columns 5--8 to the improved policy "
           "$\\pi_{k+1}$ (relative policy error and paired cost gap against the reference "
           "$\\psi_B$ on the 200 validation paths).")
    if pi1 is not None:
        cap += f" The first improved policy $\\pi_1$ matches its (clipped) closed form to a relative error of {pi1:.3f}."
    _latex_table(cap, "tab:b2-convergence",
                 ["$k$", "$\\phi$ spread", "$w_\\xi(0,0,1)$", "$J(\\pi_k)$", "$k{+}1$",
                  "rel.\\ err.\\ $\\pi_{k+1}$", "gap $\\pi_{k+1}$", "change"], tex, "rrrrrrrr")


def print_critic_check(rows):
    print(f"{'tag':18s} {'iters':>5s} {'best k':>6s} {'critic w(0,0,1)':>15s} "
          f"{'J(pi_best) 200 paths':>20s} {'cost 1000 paths':>15s}   (w_B(0,0,1) = 1.0212)")
    tex = []
    for r in _sorted(rows):
        it = r.get("outer_iterations", [])
        bk = r.get("best_k")
        j_best = it[bk - 1]["cost"] if bk and 0 < bk <= len(it) else float("nan")
        w_last = it[-1]["w0_critic"] if it else float("nan")
        print(f"{r['tag']:18s} {len(it):5d} {str(bk):>6s} {w_last:15.4f} {j_best:20.4f} "
              f"{r['cost_mean']:15.4f}")
        tex.append([r["N"], r["seed"], len(it), bk, f"{w_last:.4f}", f"{j_best:.4f}",
                    f"{r['cost_mean']:.4f}"])
    _latex_table("A2 on Benchmark B, VR critic: number of policy iterations, the returned "
                 "iteration, the critic value $w_\\xi(0,0,1)$ of the last evaluation phase, the "
                 "simulated cost of the returned policy on the 200 validation paths and its "
                 "unregularized cost on 1000 paths. The PDE value is $w_B(0,0,1)=1.0212$.",
                 "tab:b2-critic-check",
                 ["$N$", "seed", "iters", "best $k$", "$w_\\xi(0,0,1)$", "$J(\\pi_{\\rm best})$", "cost"],
                 _with_midrules(tex, [r["N"] for r in _sorted(rows)]), "rrrrrrr")


# ============================================================================
# Figures (same as A)
# ============================================================================
def _reward_curve(r):
    it = r.get("outer_iterations", [])
    if not it:
        return np.array([]), np.array([]), float("nan")
    J = [it[0]["cost_pi_k"]] + [o["cost"] for o in it]
    j_ref = float(np.mean([o["cost"] - o["gap"] for o in it]))     # J(psi_B) on the same paths
    return np.arange(len(J)), -np.array(J), -j_ref


def plot_episode_rewards(r, ax=None, color="C0", label_prefix=""):
    k, rew, rew_ref = _reward_curve(r)
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    ax.plot(k, rew, "o-", color=color, ms=4, label=label_prefix + r"$-J(\pi_k)$")
    ax.axhline(rew_ref, color="k", ls="--", lw=1, label=r"$-J(\psi_B)$")
    bk = r.get("best_k")
    if bk is not None and bk < len(rew):
        ax.plot([bk], [rew[bk]], "o", ms=9, mfc="none", mec="C3", mew=1.5, label=f"returned ($k={bk}$)")
    ax.set_yscale("symlog", linthresh=1.0)
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.set_xlabel("policy iteration k")
    ax.set_ylabel("reward = -cost")
    ax.set_title(r["tag"] + " (B)", fontsize=9)
    ax.legend(fontsize=7)
    return ax


def plot_reward_grid(runs, ncols=3):
    n = len(runs)
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.5 * nrows), squeeze=False)
    axes = axes.reshape(-1)
    for ax, r in zip(axes, runs):
        plot_episode_rewards(r, ax=ax)
    for ax in axes[n:]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def plot_critic_loss_grid(runs, ncols=3, window=200):
    n = len(runs)
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.5 * nrows), squeeze=False)
    axes = axes.reshape(-1)
    for ax, r in zip(axes, runs):
        d = load_run_npz(r["tag"])
        td = d["critic_td"] if "critic_td" in d.files else np.array([])
        if td.size == 0:
            ax.text(0.5, 0.5, "no critic loss saved", ha="center", transform=ax.transAxes)
        else:
            ax.plot(td, color="C0", alpha=0.25, lw=0.5, label="raw")
            w = min(window, max(1, len(td) // 20))
            if len(td) >= w > 1:
                ax.plot(np.arange(w - 1, len(td)), np.convolve(td, np.ones(w) / w, mode="valid"),
                        color="C1", label=f"{w}-step rolling mean")
            K = max(len(r.get("outer_iterations", [])), 1)
            for k in range(1, K):
                ax.axvline(k * len(td) / K, color="grey", lw=0.6, ls=":")
            ax.set_yscale("log")
            ax.legend(fontsize=7)
        ax.set_xlabel("critic step")
        ax.set_ylabel("critic loss")
        ax.set_title(r["tag"] + " (B)", fontsize=9)
    for ax in axes[n:]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def _binned_mean(t, x, values, bins, t_range, x_range):
    sum_h, t_edges, x_edges = np.histogram2d(t, x, bins=bins, range=[t_range, x_range], weights=values)
    count_h, _, _ = np.histogram2d(t, x, bins=bins, range=[t_range, x_range])
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_h = np.where(count_h > 0, sum_h / count_h, np.nan)
    return mean_h, count_h, t_edges, x_edges


def plot_error_heatmap(tag, which="cov", bins=25):
    d = load_run_npz(tag)
    t, x = d[f"{which}_t"], d[f"{which}_x"]
    err = np.abs(d[f"{which}_psi_hat"] - d[f"{which}_psi_star"])
    mean_err, count, t_edges, x_edges = _binned_mean(
        t, x, err, bins, (0, T_HORIZON), (float(x.min()), float(x.max())))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    im0 = axes[0].pcolormesh(t_edges, x_edges, mean_err.T, cmap="inferno", shading="auto")
    fig.colorbar(im0, ax=axes[0], label="mean |psi_hat - psi_B|")
    axes[0].set_title(f"{tag} (A2, Benchmark B)\nerror concentration ({which})", fontsize=9)
    im1 = axes[1].pcolormesh(t_edges, x_edges, count.T, cmap="viridis", shading="auto")
    fig.colorbar(im1, ax=axes[1], label="test-point count (exposure)")
    axes[1].set_title(f"{tag} (A2, Benchmark B)\npoint density ({which})", fontsize=9)
    for ax in axes:
        ax.set_xlabel("t"); ax.set_ylabel("X")
        ax.axhline(X_MIN, color="cyan", ls="--", lw=1)
        ax.axhline(X_MAX, color="cyan", ls="--", lw=1)
    fig.tight_layout()
    return fig


def stratified_error_by_region(tag, which="cov", n_bins=5):
    d = load_run_npz(tag)
    x = d[f"{which}_x"]
    diff = d[f"{which}_psi_hat"] - d[f"{which}_psi_star"]
    edges = np.linspace(x.min(), x.max(), n_bins + 1)
    print(f"{tag} ({which}): L2 error by X-region")
    tex = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (x >= lo) & ((x < hi) if i < n_bins - 1 else (x <= hi))
        n = int(mask.sum())
        l2 = float(np.sqrt(np.mean(diff[mask] ** 2))) if n else float("nan")
        print(f"  X in [{lo:.2f}, {hi:.2f}):  n={n:4d}  L2={l2:.2e}")
        tex.append([f"$[{lo:.2f}, {hi:.2f})$", n, _tex_e(l2)])
    _latex_table(f"A2 on Benchmark B: {'coverage' if which == 'cov' else 'occupancy'} $L^2$ policy "
                 f"error by $X$-region ({tag.replace('_', ' ')}).",
                 f"tab:b2-stratified-{tag}-{which}".replace(".", ""),
                 ["$X$-region", "$n$", "$L^2$ error"], tex, "lrr")
    return tex


def _load_policy(tag):
    """Rebuild the returned (sell-only) Hamiltonian policy from the saved weights and CHECK it
    against the saved psi_hat on the coverage test points."""
    import torch
    import zhl_pi_agent as za
    if not _B_TAG:
        load_all()
    ck = torch.load(os.path.join(RUNS_DIR, f"{_B_TAG[tag]}_weights.pt"), map_location="cpu",
                    weights_only=False)
    sd = ck["policy_net"] if ck.get("policy_net") is not None else ck["critic"]
    layers = sum(1 for k in sd if k.endswith(".weight")) - 1
    hidden = sd["net.0.weight"].shape[0]
    dt = T_HORIZON / ck["N"]
    d = load_run_npz(tag)
    S = torch.tensor(np.stack([d["cov_t"], d["cov_phi"], d["cov_x"]], 1), dtype=torch.float32)
    best = None
    for scale in (10.0, 1.0):
        net = za.MLP(hidden, layers, scale)
        net.load_state_dict(sd)
        pol = za.HamiltonianPolicy(net, KAPPA, dt, T_HORIZON, ck.get("improvement", "discrete"),
                                   constraint=ck.get("constraint", "sell"))
        err = float(np.max(np.abs(pol(S).numpy() - d["cov_psi_hat"])))
        if best is None or err < best[0]:
            best = (err, pol)
    if best[0] > 1e-3:
        print(f"  WARNING: rebuilt policy differs from the saved psi_hat by {best[0]:.2e}")
    return best[1]


def reevaluate_on_core_range(tag, n_test_points=1000, seed=123):
    import torch
    import benchmark_B_eval as be
    policy = _load_policy(tag)
    rng = np.random.default_rng(seed)
    ts = rng.uniform(0, T_HORIZON, n_test_points)
    xs = rng.uniform(X_MIN, X_MAX, n_test_points)
    phis = rng.uniform(-2, 2, n_test_points)
    s = torch.tensor(np.stack([ts, phis, xs], 1), dtype=torch.float32)
    psi_hat = policy(s).numpy().ravel()
    psi_ref = be.psi_ref(ts, phis, xs)
    l2_core = float(np.sqrt(np.mean((psi_hat - psi_ref) ** 2)))
    print(f"{tag}: l2_coverage on CORE [X_MIN,X_MAX] range = {l2_core:.2e} "
          f"(compare to full-range l2_coverage in the summary table)")
    return l2_core


# ============================================================================
# VR vs TD, one configuration
# ============================================================================
def compare_vr_td(all_rows, N=TD_COMPARE[0], seed=TD_COMPARE[1]):
    vr = [r for r in all_rows if r["loss"] == "VR" and r["N"] == N and r["seed"] == seed]
    td = [r for r in all_rows if r["loss"] == "TD" and r["N"] == N and r["seed"] == seed]
    if not vr or not td:
        print(f"(VR and TD runs for N={N}, seed {seed} not both found)")
        return None
    vr, td = vr[0], td[0]
    items = [("L2 occupancy", "l2_occupancy", "e"), ("L2 coverage", "l2_coverage", "e"),
             ("relative error", "relative_error", "f"),
             ("L2 trade region", "l2_occ_trade", "e"), ("L2 boundary band", "l2_occ_band", "e"),
             ("false trades", "false_trade_rate", "p"), ("missed trades", "missed_trade_rate", "p"),
             ("gap vs psi_B", "gap_mean", "f"), ("gap 95% CI", "gap_ci95", "f"),
             ("critic w(0,0,1)", "critic_critic_w0", "f"),
             ("critic value L2", "critic_value_l2_occ", "e"),
             ("critic d/dphi L2", "critic_grad_l2_occ", "e"),
             ("policy iterations", "num_outer_run", "i"), ("returned k", "best_k", "i"),
             ("training time [s]", "wall_clock_seconds", "i")]
    fmt = {"e": lambda v: f"{v:.2e}", "f": lambda v: f"{v:.4f}", "p": lambda v: f"{100 * v:.1f}%",
           "i": lambda v: f"{int(v)}"}
    texf = {"e": _tex_e, "f": lambda v: f"{v:.4f}", "p": lambda v: f"{100 * v:.1f}\\%",
            "i": lambda v: f"{int(v)}"}
    print(f"VR vs TD critic loss, Benchmark B, N={N}, seed {seed}")
    print(f"{'':20s} {'VR':>12s} {'TD':>12s}")
    tex = []
    for name, k, t in items:
        a, b = vr.get(k, np.nan), td.get(k, np.nan)
        a = np.nan if a is None else a
        b = np.nan if b is None else b
        print(f"{name:20s} {fmt[t](a) if np.isfinite(a) else '--':>12s} "
              f"{fmt[t](b) if np.isfinite(b) else '--':>12s}")
        tex.append([name.replace("psi_B", r"$\psi_B$").replace("%", "\\%"),
                    texf[t](a) if np.isfinite(a) else "--", texf[t](b) if np.isfinite(b) else "--"])
    _latex_table(f"A2 on Benchmark B: VR against TD critic loss for one configuration ($N={N}$, "
                 f"seed {seed}). The TD variant was run only as a check on Benchmark B; the full "
                 "VR/TD comparison is on Benchmark A.", "tab:b2-vr-td",
                 ["", "VR", "TD"], tex, "lrr")

    # figure: policy iteration curves + error over time
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for r, c, lab in ((vr, "C0", "VR "), (td, "C1", "TD ")):
        k, rew, rew_ref = _reward_curve(r)
        ax[0].plot(k, -rew, "o-", color=c, ms=4, label=lab + r"$J(\pi_k)$")
        it = r.get("outer_iterations", [])
        ax[1].semilogy([o["k"] + 1 for o in it], [o["rel_policy_error"] for o in it], "o-", color=c,
                       ms=4, label=lab.strip())
        d = load_run_npz(r["tag"])
        edges = np.linspace(0, T_HORIZON, 25)
        mid = 0.5 * (edges[1:] + edges[:-1])
        e = d["occ_psi_hat"] - d["occ_psi_star"]
        idx = np.clip(np.digitize(d["occ_t"], edges) - 1, 0, len(mid) - 1)
        rms = [np.sqrt(np.mean(e[idx == j] ** 2)) if np.any(idx == j) else np.nan for j in range(len(mid))]
        ax[2].semilogy(mid, rms, "-o", ms=3, color=c, label=lab.strip())
    ax[0].axhline(-rew_ref, color="k", ls="--", lw=1, label=r"$J(\psi_B)$")
    ax[0].set_yscale("log"); ax[0].set_xlabel("policy iteration k"); ax[0].set_ylabel("cost (200 paths)")
    ax[0].set_title("cost of $\\pi_k$")
    ax[1].set_xlabel("k"); ax[1].set_title(r"relative error of $\pi_k$ vs $\psi_B$")
    ax[2].set_xlabel("t (hours)"); ax[2].set_title(r"RMS $|\hat\psi-\psi_B|$ over time (occupancy)")
    for a in ax:
        a.legend(fontsize=8)
    for a in ax[:2]:
        a.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    fig.suptitle(f"Benchmark B: VR vs TD critic loss, N={N}, seed {seed}")
    fig.tight_layout()
    return fig


# ============================================================================
# Run everything
# ============================================================================
def _section(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def _save(fig, name):
    if fig is None:
        return
    path = os.path.join(OUT_DIR, name)
    try:
        fig.savefig(path, dpi=150)
    except OSError:
        import time
        path = os.path.join(OUT_DIR, name.replace(".png", time.strftime("_%H%M%S.png")))
        fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved {path}")


if __name__ == "__main__":
    import sys
    buf = io.StringIO()

    class _Tee:
        def __init__(self, stream):
            self.stream = stream

        def write(self, s):
            buf.write(s)
            return self.stream.write(s)

        def flush(self):
            self.stream.flush()

    _old = sys.stdout
    sys.stdout = _Tee(_old)

    all_rows = load_all()
    vr_rows = [r for r in all_rows if r["loss"] == "VR"]
    terms = load_reference_terms()
    tags = {r["tag"] for r in vr_rows}
    print(f"{len(all_rows)} Benchmark-B runs loaded from '{RUNS_DIR}' ({len(vr_rows)} VR, "
          f"{sum(r['loss'] == 'TD' for r in all_rows)} TD). Main tables use VR only.")

    _section("Sample sizes (K's)")
    print_sample_sizes(all_rows)
    _section("Full sweep (VR): summary table")
    print_summary_table(vr_rows)
    _section("Seed-averaged per N (VR)")
    grouped_means(vr_rows)
    _section("Unregularized cost and paired gap vs psi_B (95% CI)")
    print_cost_table(vr_rows)
    _section("Reference terms per N")
    print_reference_terms(terms)
    _section("Cost decomposition: gap + (J_N(psi_B) - w_B)")
    print_cost_decomposition(vr_rows, terms)
    _section("Trade / no-trade region (VR)")
    print_trade_region_table(vr_rows)
    _section(f"Policy iteration of the base run {BASE_TAG}")
    print_convergence_table(vr_rows, BASE_TAG)
    _section("Critic check: w(0,0,1) vs simulated cost")
    print_critic_check(vr_rows)
    _section("Critic errors against the reference")
    print_critic_error_table(vr_rows)
    _section(f"VR vs TD, N={TD_COMPARE[0]}, seed {TD_COMPARE[1]}")
    _save(compare_vr_td(all_rows), f"vr_vs_td_N{TD_COMPARE[0]}_seed{TD_COMPARE[1]}.png")

    base_N = 144
    worst = max((r for r in vr_rows if r["N"] == base_N), key=lambda r: r["gap_mean"], default=None)
    deep_dive = [BASE_TAG] + ([worst["tag"]] if worst else [])
    deep_dive = [t for t in dict.fromkeys(deep_dive) if t in tags]

    _section("Reward curves (one point per policy iteration) and critic loss (VR)")
    runs = _sorted(vr_rows)
    if runs:
        _save(plot_reward_grid(runs), "reward_grid_VR.png")
        _save(plot_critic_loss_grid(runs), "critic_loss_grid_VR.png")

    _section(f"Deep dive: base run {BASE_TAG} + worst seed at N={base_N} {deep_dive[1:]}")
    for tag in deep_dive:
        for which in ("cov", "occ"):
            _save(plot_error_heatmap(tag, which=which), f"heatmap_{tag}_{which}.png")
        stratified_error_by_region(tag, which="cov")
        missed_trade_detail(tag)
        try:
            reevaluate_on_core_range(tag)
        except Exception as e:
            print(f"  (core-range check skipped: {e})")

    with open(os.path.join(OUT_DIR, "tables.tex"), "w") as f:
        f.write("% Generated by analyze_b2.py -- needs \\usepackage{booktabs}\n\n")
        f.write("\n".join(_LATEX))
    print(f"\nLaTeX tables written to {os.path.join(OUT_DIR, 'tables.tex')}")
    sys.stdout = _old
    with open(os.path.join(OUT_DIR, "analysis_output.txt"), "w") as f:
        f.write(buf.getvalue())
    print(f"All printed output saved to {os.path.join(OUT_DIR, 'analysis_output.txt')}")
